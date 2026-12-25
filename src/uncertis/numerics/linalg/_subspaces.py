"""Subspaces of rational vectors, in reduced row echelon form.

The structure of a Lie algebra, or the number of conserved quantities of a system,
follows from ranks of matrices. With rounded numbers a rank is a decision about a
tolerance; with fractions it is a fact. A subspace is kept
as the rows of its reduced echelon form. This form is unique, so two subspaces are
equal if and only if their bases are equal.

Main entry points:
    ``Echelon``: a subspace that grows vector by vector.
    ``null_space``, ``solved``, ``spanned``, ``meet``: linear algebra with fractions.
    ``fraction_of``: the exact rational value of a number.

Assumptions:
    Vectors have a few hundred entries at most; the numbers may become long.

Common pitfalls:
    - A float is taken with its exact binary value: ``0.1`` is not one tenth.

References:
    [REF-GOLUB-VANLOAN-2013], [REF-DE-GRAAF-2000].

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import source as _source

__all__ = [
    "Basis",
    "Echelon",
    "Sparse",
    "Vector",
    "fraction_of",
    "meet",
    "null_space",
    "solved",
    "spanned",
    "sparse",
]

Vector = tuple[Fraction, ...]
Basis = tuple[Vector, ...]
Sparse = dict[int, Fraction]

_ZERO = Fraction(0)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def fraction_of(value: Any, name: str = "entry") -> Fraction:
    """Return a finite real number as a fraction.

    Raises:
        TypeError: If the value is not a real number.
        ValueError: If it is not finite.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"{name} must be an integer, a fraction or a float")
    try:
        return Fraction(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{name} must be finite") from None


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def sparse(vector: Sequence[Any]) -> Sparse:
    """Return the entries that are not zero.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    return {i: Fraction(v) for i, v in enumerate(vector) if v}


class Echelon:
    """A subspace given by the rows of its reduced echelon form.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """

    __slots__ = ("_columns", "rows", "size")

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def __init__(self, size: int, vectors: Iterable[Sequence[Any]] = ()) -> None:
        """Start with the span of some vectors.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        self.size = size
        self.rows: dict[int, Sparse] = {}
        self._columns: dict[int, set[int]] = {}
        for vector in vectors:
            self.add(sparse(vector))

    @property
    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def dimension(self) -> int:
        """Return the dimension of the subspace.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return len(self.rows)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def reduced(self, vector: Mapping[int, Fraction]) -> Sparse:
        """Return the representative of a vector without entries at the pivots.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        rest = {i: v for i, v in vector.items() if v}
        for pivot in [i for i in rest if i in self.rows]:
            factor = rest[pivot]
            for i, v in self.rows[pivot].items():
                value = rest.get(i, _ZERO) - factor * v
                if value:
                    rest[i] = value
                else:
                    rest.pop(i, None)
        return rest

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def add(self, vector: Mapping[int, Fraction]) -> bool:
        """Add a vector and say whether the dimension has grown.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        rest = self.reduced(vector)
        if not rest:
            return False
        pivot = min(rest)
        scale = rest[pivot]
        row = {i: v / scale for i, v in rest.items()}
        for other in tuple(self._columns.get(pivot, ())):
            target = self.rows[other]
            factor = target[pivot]
            for i, v in row.items():
                value = target.get(i, _ZERO) - factor * v
                if value:
                    target[i] = value
                    self._columns.setdefault(i, set()).add(other)
                else:
                    target.pop(i, None)
                    self._columns.get(i, set()).discard(other)
        self.rows[pivot] = row
        for i in row:
            self._columns.setdefault(i, set()).add(pivot)
        return True

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def contains(self, vector: Mapping[int, Fraction]) -> bool:
        """Say whether a vector lies in the subspace.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return not self.reduced(vector)

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def basis(self) -> Basis:
        """Return the rows of the reduced echelon form.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        return tuple(
            tuple(self.rows[p].get(i, _ZERO) for i in range(self.size))
            for p in sorted(self.rows)
        )

    @_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
    def coordinates(self, vector: Mapping[int, Fraction]) -> Vector | None:
        """Return the coordinates in :meth:`basis`, or ``None`` outside the span.

        References:
            [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

        """
        if self.reduced(vector):
            return None
        return tuple(vector.get(p, _ZERO) for p in sorted(self.rows))


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def spanned(vectors: Iterable[Sequence[Any]], size: int) -> Basis:
    """Return the unique reduced basis of a span.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    return Echelon(size, vectors).basis()


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def null_space(rows: Iterable[Mapping[int, Fraction]], size: int) -> Basis:
    """Return the reduced basis of all ``x`` with ``row . x = 0`` for every row.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    form = Echelon(size)
    for row in rows:
        form.add(row)
    found = []
    for free in range(size):
        if free in form.rows:
            continue
        vector = [_ZERO] * size
        vector[free] = Fraction(1)
        for pivot, row in form.rows.items():
            vector[pivot] = -row.get(free, _ZERO)
        found.append(vector)
    return spanned(found, size)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def solved(
    rows: Iterable[tuple[Mapping[int, Fraction], Fraction]], size: int
) -> Vector | None:
    """Return one solution of ``row . x = value`` for all rows, or ``None``.

    The free unknowns are zero.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    form = Echelon(size + 1)
    for row, value in rows:
        form.add({**row, size: value} if value else row)
        if size in form.rows:
            return None
    vector = [_ZERO] * size
    for pivot, entries in form.rows.items():
        vector[pivot] = entries.get(size, _ZERO)
    return tuple(vector)


@_source("REF-GOLUB-VANLOAN-2013", where=None, relation="background")
def meet(first: Basis, second: Basis, size: int) -> Basis:
    """Return the reduced basis of the intersection of two subspaces.

    References:
        [REF-GOLUB-VANLOAN-2013]. No numbered equation is evaluated.

    """
    if not first or not second:
        return ()
    count = len(first)
    rows = [
        {
            **{i: v[k] for i, v in enumerate(first) if v[k]},
            **{count + i: -v[k] for i, v in enumerate(second) if v[k]},
        }
        for k in range(size)
    ]
    found = []
    for weights in null_space(rows, count + len(second)):
        found.append(
            [
                sum((w * v[k] for w, v in zip(weights, first, strict=False)), _ZERO)
                for k in range(size)
            ]
        )
    return spanned(found, size)
