"""Tensor trains from single entries: interpolation on crosses.

A model with many inputs cannot be run for every combination of values. If its
table has small ranks it need not be: a tensor train that agrees with the table on
a few well chosen lines is close to it everywhere ([EQ-TEN-CROSS-001]). The lines
are found by a pivot search between neighbouring pairs of indices. Each new pivot
is the entry with the largest error in its row and column, so the search stops when
the table is resolved to the tolerance.

Main entry points:
    ``interpolate_tensor``: a train from a function of the indices.

Assumptions:
    The function is deterministic. Its values are stored and never computed twice.

Common pitfalls:
    - A narrow peak that no visited line meets stays unseen. The result is tested
      at random entries, and the largest deviation found there is reported.

References:
    [EQ-TEN-CROSS-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010],
    [REF-GOREINOV-ETAL-2010], [REF-DOLGOV-SAVOSTYANOV-2014].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real, seeded_generator
from uncertis.numerics.tensor.train import TensorTrain

__all__ = ["CrossResult", "interpolate_tensor"]

Index = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class CrossResult:
    """A tensor train found from single entries.

    Attributes:
        train: The train.
        evaluations: Number of different entries that were computed.
        pivot_error: Largest error of an entry that was seen in the last sweep.
        sampled_error: Largest error at random entries that took no part in the
            construction.
        scale: Largest entry that was seen.
        converged: Whether both errors met the tolerance times the scale.

    References:
        [EQ-TEN-CROSS-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010].

    """

    train: TensorTrain
    evaluations: int
    pivot_error: float
    sampled_error: float
    scale: float
    converged: bool


class _Cross:
    """Index sets of a cross interpolation and the table of known entries.

    ``left[k]`` holds values of the first ``k`` indices, ``right[k]`` values of
    the indices from ``k`` on; both have the same length for the same ``k``.

    References:
        [EQ-TEN-CROSS-001].

    """

    @_equation("EQ-TEN-CROSS-001")
    def __init__(
        self,
        function: Callable[[Index], float],
        shape: Sequence[int],
        start: Index,
        batch: Callable[[Sequence[Index]], Sequence[float]] | None = None,
    ) -> None:
        """Begin with the lines through one entry.

        References:
            [EQ-TEN-CROSS-001]. No equation is evaluated.

        """
        self.function = function
        self.batch = batch
        self.shape = tuple(shape)
        self.known: dict[Index, float] = {}
        self.missed: list[Index] = []
        self.scale = 0.0
        d = len(self.shape)
        self.left: list[list[Index]] = [[start[:k]] for k in range(d)]
        self.right: list[list[Index]] = [[start[k:]] for k in range(d + 1)]

    @_equation("EQ-TEN-CROSS-001")
    def entry(self, index: Index) -> float:
        """Return an entry of the table, computed once.

        Raises:
            ValueError: If the function returns no finite number.

        References:
            [EQ-TEN-CROSS-001]. The function of the user is evaluated.

        """
        value = self.known.get(index)
        if value is None:
            value = self._learned(index, self.function(index))
        return value

    @_equation("EQ-TEN-CROSS-001")
    def _learned(self, index: Index, found: float) -> float:
        """Store a value of the function.

        Raises:
            ValueError: If it is not finite.

        References:
            [EQ-TEN-CROSS-001]. No equation is evaluated.

        """
        value = float(found)
        if not math.isfinite(value):
            raise ValueError(f"the entry {index} is not finite")
        self.known[index] = value
        self.scale = max(self.scale, abs(value))
        return value

    @_equation("EQ-TEN-CROSS-001")
    def entries(self, indices: Sequence[Index]) -> list[float]:
        """Return several entries, together if the user has given a function for it.

        Raises:
            ValueError: If the function returns the wrong number of values or one that
                is not finite.

        References:
            [EQ-TEN-CROSS-001]. The function of the user is evaluated.

        """
        if self.batch is not None:
            new = [i for i in dict.fromkeys(indices) if i not in self.known]
            if new:
                for index, value in zip(new, self.batch(new), strict=True):
                    self._learned(index, value)
        return [self.entry(index) for index in indices]

    @_equation("EQ-TEN-CROSS-001")
    @_source("REF-DOLGOV-SAVOSTYANOV-2014", where=None, relation="background")
    def update(self, k: int, bound: float, limit: int) -> float:
        """Choose the pivots between the indices ``k`` and ``k + 1`` anew.

        The rows of the matrix are the known values of the indices before ``k``
        with every value of index ``k``; the columns are index ``k + 1`` with the
        known values of the indices behind it. The matrix is approximated by an
        elimination with rook pivots.

        Returns:
            The largest remaining error that was seen.

        Equation:
            [EQ-TEN-CROSS-001].

        References:
            [EQ-TEN-CROSS-001], [REF-DOLGOV-SAVOSTYANOV-2014].

        """
        rows = [(*a, i) for a in self.left[k] for i in range(self.shape[k])]
        columns = [(j, *b) for j in range(self.shape[k + 1]) for b in self.right[k + 2]]
        # The old pivots are tried first; they are usually still good ones.
        row_place = {a: i for i, a in enumerate(rows)}
        column_place = {b: j for j, b in enumerate(columns)}
        waiting = [
            (row_place[a], column_place[b])
            for a, b in zip(self.left[k + 1], self.right[k + 1], strict=False)
            if a in row_place and b in column_place
        ]
        # An entry that the last test missed gives a row or a column to start in.
        hints: list[tuple[int | None, int | None]] = [
            (row_place.get(a[: k + 1]), column_place.get(a[k + 1 :]))
            for a in self.missed
        ]
        lower: list[list[float]] = []
        upper: list[list[float]] = []
        used_rows: list[int] = []
        used_columns: list[int] = []

        @_equation("EQ-TEN-CROSS-001")
        def column_rest(j: int) -> list[float]:
            """Return the error of the approximation along one column.

            References:
                [EQ-TEN-CROSS-001]. The terms found so far are subtracted.

            """
            line = self.entries([(*a, *columns[j]) for a in rows])
            for low, high in zip(lower, upper, strict=True):
                v = high[j]
                if v:
                    line = [a - v * b for a, b in zip(line, low, strict=True)]
            for i in used_rows:
                line[i] = 0.0
            return line

        @_equation("EQ-TEN-CROSS-001")
        def row_rest(i: int) -> list[float]:
            """Return the error of the approximation along one row.

            References:
                [EQ-TEN-CROSS-001]. The terms found so far are subtracted.

            """
            line = self.entries([(*rows[i], *b) for b in columns])
            for low, high in zip(lower, upper, strict=True):
                v = low[i]
                if v:
                    line = [a - v * b for a, b in zip(line, high, strict=True)]
            for j in used_columns:
                line[j] = 0.0
            return line

        remaining = 0.0
        size = min(len(rows), len(columns), limit)
        tried = 0
        while len(used_rows) < size:
            given = False
            if waiting:
                i, j = waiting.pop(0)
                if i in used_rows or j in used_columns:
                    continue
                column = column_rest(j)
                # A known pivot stays unless it is small in its column.
                given = abs(column[i]) > 0.05 * max(map(abs, column))
                line = row_rest(i) if given else []
                counted = False
            else:
                counted = not hints
                first, second = hints.pop(0) if hints else (None, None)
                if second is None or second in used_columns:
                    if first is None or first in used_rows:
                        # Start in a row that starts and pivots left out so far.
                        free = [r for r in range(len(rows)) if r not in used_rows]
                        first = free[(len(free) * (2 * tried + 1)) // 6]
                    line = row_rest(first)
                    second = max(range(len(columns)), key=lambda c: abs(line[c]))
                j = second
                column = column_rest(j)
            for _ in range(0 if given else 4):
                i = max(range(len(rows)), key=lambda r: abs(column[r]))
                line = row_rest(i)
                best = max(range(len(columns)), key=lambda c: abs(line[c]))
                if abs(line[best]) <= abs(line[j]):
                    break
                j = best
                column = column_rest(j)
            pivot = column[i]
            if abs(pivot) <= bound:
                remaining = max(remaining, abs(pivot))
                tried += int(counted)
                if tried >= 3:
                    break
                continue
            used_rows.append(i)
            used_columns.append(j)
            lower.append([v / pivot for v in column])
            upper.append(line)
        if used_rows:
            self.left[k + 1] = [rows[i] for i in used_rows]
            self.right[k + 1] = [columns[j] for j in used_columns]
        return remaining

    @_equation("EQ-TEN-CROSS-001")
    @_source("REF-OSELEDETS-TYRTYSHNIKOV-2010", where=None, relation="background")
    def train(self) -> TensorTrain:
        """Return the train that agrees with the table on all lines.

        Equation:
            [EQ-TEN-CROSS-001].

        References:
            [EQ-TEN-CROSS-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010].

        """
        d = len(self.shape)
        cores = []
        for k in range(d):
            core = [
                [
                    self.entries([(*a, i, *b) for b in self.right[k + 1]])
                    for a in self.left[k]
                ]
                for i in range(self.shape[k])
            ]
            if k < d - 1:
                pivots = [
                    [self.entry((*a, *b)) for b in self.right[k + 1]]
                    for a in self.left[k + 1]
                ]
                factor = _factored(pivots)
                core = [[_divided(row, factor) for row in m] for m in core]
            cores.append(core)
        return TensorTrain(cores)


_Factor = tuple[list[list[float]], list[int], list[int]]


@_equation("EQ-TEN-CROSS-001")
@_source("REF-GOREINOV-ETAL-2010", where=None, relation="background")
def _factored(matrix: Sequence[Sequence[float]]) -> _Factor:
    """Factorize a small matrix with complete pivoting.

    Raises:
        ArithmeticError: If it is singular.

    References:
        [EQ-TEN-CROSS-001], [REF-GOREINOV-ETAL-2010]. Large pivots keep the
        quotient of a line and the pivot matrix small.

    """
    n = len(matrix)
    a = [list(row) for row in matrix]
    rows, columns = list(range(n)), list(range(n))
    for k in range(n):
        p, q = max(
            ((i, j) for i in range(k, n) for j in range(k, n)),
            key=lambda ij: abs(a[ij[0]][ij[1]]),
        )
        a[k], a[p] = a[p], a[k]
        rows[k], rows[p] = rows[p], rows[k]
        for row in a:
            row[k], row[q] = row[q], row[k]
        columns[k], columns[q] = columns[q], columns[k]
        if a[k][k] == 0.0:
            raise ArithmeticError("the pivot matrix is singular")
        for i in range(k + 1, n):
            factor = a[i][k] / a[k][k]
            a[i][k] = factor
            for j in range(k + 1, n):
                a[i][j] -= factor * a[k][j]
    return a, rows, columns


@_equation("EQ-TEN-CROSS-001")
def _divided(row: Sequence[float], factor: _Factor) -> list[float]:
    """Return ``x`` with ``x P = row`` for a factorized matrix ``P``.

    References:
        [EQ-TEN-CROSS-001]. Two triangular systems are solved.

    """
    a, rows, columns = factor
    n = len(row)
    y = [0.0] * n
    for k in range(n):
        y[k] = (row[columns[k]] - sum(y[i] * a[i][k] for i in range(k))) / a[k][k]
    for k in reversed(range(n)):
        y[k] -= sum(y[i] * a[i][k] for i in range(k + 1, n))
    x = [0.0] * n
    for k in range(n):
        x[rows[k]] = y[k]
    return x


@_equation("EQ-TEN-CROSS-001")
@_source("REF-OSELEDETS-TYRTYSHNIKOV-2010", where=None, relation="background")
@_source("REF-GOREINOV-ETAL-2010", where=None, relation="background")
@_source("REF-DOLGOV-SAVOSTYANOV-2014", where=None, relation="background")
def interpolate_tensor(
    function: Callable[[Index], float],
    shape: Sequence[int],
    *,
    tolerance: float = 1e-8,
    max_rank: int = 60,
    max_sweeps: int = 24,
    samples: int = 200,
    starts: Sequence[Index] = (),
    batch: Callable[[Sequence[Index]], Sequence[float]] | None = None,
    seed: int = 0,
) -> CrossResult:
    """Return a tensor train for a table that is given by a function.

    Args:
        function: Returns the entry for a tuple of indices.
        shape: The lengths of the indices.
        tolerance: Largest error of an entry relative to the largest entry.
        max_rank: Largest rank.
        max_sweeps: Largest number of sweeps over all neighbouring pairs.
        samples: Number of random entries for the final test. A deviation above
            the tolerance starts further sweeps from there.
        starts: Entries that must not be missed, for example the peaks of a density.
            The search begins there, and every test contains them.
        batch: Returns the entries for many tuples of indices at once, the same ones
            as ``function``. It is used where whole lines are needed.
        seed: Seed of the random entries.

    Returns:
        The train with its errors.

    Raises:
        ValueError: If an argument is out of range or an entry is not finite.

    Equation:
        [EQ-TEN-CROSS-001].

    References:
        [EQ-TEN-CROSS-001], [REF-OSELEDETS-TYRTYSHNIKOV-2010],
        [REF-GOREINOV-ETAL-2010], [REF-DOLGOV-SAVOSTYANOV-2014].

    """
    lengths = tuple(integer_at_least(n, "shape") for n in shape)
    wanted = positive_real(tolerance, "tolerance")
    limit = integer_at_least(max_rank, "max_rank")
    integer_at_least(max_sweeps, "max_sweeps")
    integer_at_least(samples, "samples", minimum=0)
    if not lengths:
        raise ValueError("shape must not be empty")
    d = len(lengths)
    draw = seeded_generator(seed)
    if d == 1:
        line = [(i,) for i in range(lengths[0])]
        values = _Cross(function, lengths, (0,), batch).entries(line)
        top = max(map(abs, values))
        return CrossResult(
            TensorTrain([[[[v]] for v in values]]), lengths[0], 0.0, 0.0, top, True
        )
    given = [tuple(int(i) for i in index) for index in starts]
    for index in given:
        if len(index) != d or any(
            not 0 <= i < n for i, n in zip(index, lengths, strict=False)
        ):
            raise ValueError(f"the start {index} is not an entry of the table")
    # The best of a few random entries is the first pivot.
    seeds = [tuple(draw.randrange(n) for n in lengths) for _ in range(20)]
    probe = _Cross(function, lengths, seeds[0], batch)
    probe.entries([*given, *seeds])
    first = max([*given, *seeds], key=lambda index: abs(probe.entry(index)))
    if probe.entry(first) == 0.0:
        seeds = [tuple(draw.randrange(n) for n in lengths) for _ in range(samples)]
        first = max([first, *seeds], key=lambda index: abs(probe.entry(index)))
    if probe.entry(first) == 0.0:
        # No entry differs from zero as far as the test of this method can tell.
        nothing = TensorTrain([[[[0.0]]] * n for n in lengths])
        return CrossResult(nothing, len(probe.known), 0.0, 0.0, 0.0, True)
    cross = _Cross(function, lengths, first, batch)
    cross.known, cross.scale = probe.known, probe.scale
    for index in given:
        _inserted(cross, index)
    error = sampled = math.inf
    train: TensorTrain | None = None
    # Pivots below this share of the tolerance are not used.
    share = 0.3
    for sweep in range(max_sweeps):
        ranks = [len(a) for a in cross.left]
        order = range(d - 1) if sweep % 2 == 0 else range(d - 2, -1, -1)
        bound = wanted * cross.scale
        error = max(cross.update(k, share * bound, limit) for k in order)
        settled = ranks == [len(a) for a in cross.left]
        if not settled and sweep < max_sweeps - 1:
            continue
        train = cross.train()
        # Fresh entries each time, so that the last test is independent.
        tests = [tuple(draw.randrange(n) for n in lengths) for _ in range(samples)]
        cross.entries(tests)
        gaps = sorted(
            ((abs(cross.entry(i) - train[i]), i) for i in (*given, *tests)),
            reverse=True,
        )
        sampled = gaps[0][0] if gaps else 0.0
        if sampled <= wanted * cross.scale:
            break
        # The errors of many bonds add up; every bond must become better.
        share = max(1e-4, 0.2 * share)
        cross.missed = [i for gap, i in gaps[:10] if gap > wanted * cross.scale]
        for index in cross.missed:
            _inserted(cross, index)
    assert train is not None
    top = cross.scale or 1.0
    return CrossResult(
        train=train,
        evaluations=len(cross.known),
        pivot_error=error,
        sampled_error=sampled,
        scale=cross.scale,
        converged=max(error, sampled) <= wanted * top,
    )


@_equation("EQ-TEN-CROSS-001")
def _inserted(cross: _Cross, index: Index) -> None:
    """Add the lines through one more entry to all index sets.

    References:
        [EQ-TEN-CROSS-001]. The next sweep keeps what it needs of them.

    """
    for k in range(1, len(index)):
        if index[:k] not in cross.left[k]:
            cross.left[k].append(index[:k])
        if index[k:] not in cross.right[k]:
            cross.right[k].append(index[k:])
