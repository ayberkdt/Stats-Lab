"""Lie algebras of finite dimension with exact structure theory.

A Lie algebra is a vector space with a bracket. Everything about it is contained in the
brackets of the basis vectors, ``[e_i, e_j] = sum_k c_ij^k e_k``. With rational
numbers ``c_ij^k`` all questions about the structure are questions about ranks, and
fractions answer them without a tolerance ([EQ-LIE-ALG-001]).

What the structure is good for:

- A nilpotent algebra has a group law that is a polynomial
  (:func:`~uncertis.numerics.lie.series.group_law`).
- A distance that is the same from every side exists on a group only if its algebra is
  the sum of its center and an algebra with a negative definite Killing form
  (:meth:`LieAlgebra.has_invariant_metric`). Rotations have one, poses do not.
- The functions that every Hamiltonian system on the dual space conserves come from
  the constants alone (:meth:`LieAlgebra.invariants`).

Main entry points:
    ``LieAlgebra``: brackets, series, center, radical, Levi factor, invariants.
    ``generated_algebra``: the smallest algebra that contains given matrices.

Assumptions:
    Coefficients are rational. Floats are taken with their exact binary values. The
    statements hold for the algebra over the real numbers as well, because ranks do not
    change when the field becomes larger; the names of simple parts belong to the
    algebra over the complex numbers.

Common pitfalls:
    - The brackets of rounded matrices rarely close. Give matrices with exact entries,
      or name the brackets.
    - ``radical`` is the largest solvable ideal and ``nilradical`` the largest nilpotent
      one. They differ already for the algebra of the motions of a plane.

References:
    [EQ-LIE-ALG-001], [EQ-LIE-ALG-002], [EQ-LIE-ALG-003], [EQ-LIE-ALG-004],
    [REF-DE-GRAAF-2000].

"""

from __future__ import annotations

import itertools
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries, integer_at_least
from uncertis.numerics.linalg import _subspaces as exact
from uncertis.numerics.linalg._subspaces import Basis, Echelon, Sparse, Vector

__all__ = ["LieAlgebra", "generated_algebra"]

Table = Mapping[tuple[int, int], Sparse]
ExactMatrix = tuple[Vector, ...]

_ZERO = Fraction(0)


@dataclass(frozen=True, eq=False)
class LieAlgebra:
    """A Lie algebra given by the brackets of its basis vectors.

    Args:
        names: One name for each basis vector.
        table: For ``i < j`` the entries of ``[e_i, e_j]`` that are not zero.
        matrices: Matrices with the same brackets, if there are any.

    Raises:
        ValueError: If the bracket does not satisfy the identity of Jacobi, or if the
            matrices have other brackets.

    Equation:
        [EQ-LIE-ALG-001].

    References:
        [EQ-LIE-ALG-001], [REF-DE-GRAAF-2000].

    """

    names: tuple[str, ...]
    table: Table
    matrices: tuple[ExactMatrix, ...] | None = None
    _rows: tuple[tuple[Sparse, ...], ...] = field(init=False, repr=False)

    @_equation("EQ-LIE-ALG-001")
    def __post_init__(self) -> None:
        """Complete the table and check it.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        size = len(self.names)
        if not size:
            raise ValueError("a Lie algebra needs at least one basis vector")
        if len(set(self.names)) != size:
            raise ValueError("the names of the basis vectors must be different")
        clean: dict[tuple[int, int], Sparse] = {}
        for (i, j), entries in self.table.items():
            if not 0 <= i < j < size:
                raise ValueError("the table needs pairs i < j below the dimension")
            row = {k: exact.fraction_of(v) for k, v in entries.items() if v}
            if any(not 0 <= k < size for k in row):
                raise ValueError("a bracket leaves the algebra")
            if row:
                clean[i, j] = row
        object.__setattr__(self, "names", tuple(str(n) for n in self.names))
        object.__setattr__(self, "table", clean)
        rows: list[list[Sparse]] = [[{} for _ in range(size)] for _ in range(size)]
        for (i, j), row in clean.items():
            rows[i][j] = row
            rows[j][i] = {k: -v for k, v in row.items()}
        object.__setattr__(self, "_rows", tuple(tuple(r) for r in rows))
        self._check_jacobi()
        if self.matrices is not None:
            self._check_matrices()

    @_equation("EQ-LIE-ALG-001")
    def _check_jacobi(self) -> None:
        """Check the identity of Jacobi for all triples of basis vectors.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        rows = self._rows
        for i, j, k in itertools.combinations(range(self.dimension), 3):
            if not (rows[i][j] or rows[j][k] or rows[i][k]):
                continue
            total: Sparse = {}
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                for m, v in rows[a][b].items():
                    for n, w in rows[m][c].items():
                        total[n] = total.get(n, _ZERO) + v * w
            if any(total.values()):
                triple = ", ".join(self.names[m] for m in (i, j, k))
                raise ValueError(f"the identity of Jacobi fails for {triple}")

    @_equation("EQ-LIE-ALG-001")
    def _check_matrices(self) -> None:
        """Check that the matrices have the brackets of the table.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        given = self.matrices or ()
        if len(given) != self.dimension:
            raise ValueError("one matrix is needed for each basis vector")
        flat = [_sparse_matrix(m) for m in given]
        object.__setattr__(self, "matrices", tuple(_exact_matrix(m) for m in given))
        for i, j in itertools.combinations(range(self.dimension), 2):
            wanted: dict[tuple[int, int], Fraction] = {}
            for k, v in self._rows[i][j].items():
                for place, w in flat[k].items():
                    wanted[place] = wanted.get(place, _ZERO) + v * w
            found = _commutator(flat[i], flat[j])
            if found != {p: v for p, v in wanted.items() if v}:
                raise ValueError(
                    f"the matrices of {self.names[i]} and {self.names[j]} have "
                    "another bracket"
                )

    @classmethod
    @_equation("EQ-LIE-ALG-001")
    def from_brackets(
        cls, names: Sequence[str], brackets: Mapping[tuple[str, str], Mapping[str, Any]]
    ) -> LieAlgebra:
        """Return the algebra with brackets given by names.

        Args:
            names: The basis vectors.
            brackets: For example ``{("x", "y"): {"z": 1}}``. Pairs that are left out
                commute. A pair may be given in one order only.

        Raises:
            ValueError: If a name is unknown or a pair is given twice.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        place = {name: i for i, name in enumerate(names)}
        table: dict[tuple[int, int], Sparse] = {}
        for (first, second), entries in brackets.items():
            try:
                i, j = place[first], place[second]
                row = {place[n]: exact.fraction_of(v) for n, v in entries.items()}
            except KeyError as error:
                raise ValueError(f"unknown basis vector {error.args[0]!r}") from None
            if i == j:
                if any(row.values()):
                    raise ValueError("the bracket of a vector with itself is zero")
                continue
            if i > j:
                i, j, row = j, i, {k: -v for k, v in row.items()}
            if (i, j) in table:
                raise ValueError(f"the pair {first}, {second} is given twice")
            table[i, j] = row
        return cls(tuple(names), table)

    @classmethod
    @_equation("EQ-LIE-ALG-001")
    def from_matrices(
        cls, matrices: Sequence[Sequence[Sequence[Any]]], names: Sequence[str] = ()
    ) -> LieAlgebra:
        """Return the algebra that is spanned by independent matrices.

        Raises:
            ValueError: If the matrices depend on each other or if a bracket leaves
                their span. :func:`generated_algebra` completes a set of matrices.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        if not matrices:
            raise ValueError("a Lie algebra needs at least one basis vector")
        size = len(matrices[0])
        flat = [_sparse_matrix(m, size) for m in matrices]
        wanted = tuple(names) or tuple(f"e{i + 1}" for i in range(len(matrices)))
        solver = _Coordinates(flat, size)
        table: dict[tuple[int, int], Sparse] = {}
        for i, j in itertools.combinations(range(len(matrices)), 2):
            row = solver.of(_commutator(flat[i], flat[j]))
            if row is None:
                raise ValueError(
                    f"the bracket of {wanted[i]} and {wanted[j]} leaves the span"
                )
            table[i, j] = row
        return cls(wanted, table, tuple(_exact_matrix(m) for m in matrices))

    @property
    @_equation("EQ-LIE-ALG-001")
    def dimension(self) -> int:
        """Return the number of basis vectors.

        References:
            [EQ-LIE-ALG-001]. No equation is evaluated.

        """
        return len(self.names)

    @_equation("EQ-LIE-ALG-001")
    def constant(self, i: int, j: int, k: int) -> Fraction:
        """Return ``c_ij^k``, the entry ``k`` of ``[e_i, e_j]``.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        for index in (i, j, k):
            if integer_at_least(index, "an index", 0) >= self.dimension:
                raise ValueError(f"the algebra has {self.dimension} dimensions")
        return self._rows[i][j].get(k, _ZERO)

    @_equation("EQ-LIE-ALG-001")
    def vector(self, **entries: Any) -> tuple[Any, ...]:
        """Return a vector from the entries of named basis vectors.

        Raises:
            ValueError: If a name is unknown.

        References:
            [EQ-LIE-ALG-001]. No equation is evaluated.

        """
        unknown = set(entries) - set(self.names)
        if unknown:
            raise ValueError(f"unknown basis vector {sorted(unknown)[0]!r}")
        return tuple(entries.get(name, 0) for name in self.names)

    @_equation("EQ-LIE-ALG-001")
    def bracket(self, x: Sequence[Any], y: Sequence[Any]) -> tuple[Any, ...]:
        """Return ``[x, y]`` for coordinates of any type with ``+`` and ``*``.

        Raises:
            ValueError: If a number is missing or infinite.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        if len(x) != self.dimension or len(y) != self.dimension:
            raise ValueError("a vector has the wrong number of coordinates")
        finite_entries(x, "x")
        finite_entries(y, "y")
        plain = all(isinstance(v, (int, Fraction)) for v in (*x, *y))
        result: list[Any] = [_ZERO if plain else 0.0] * self.dimension
        for (i, j), row in self.table.items():
            weight = x[i] * y[j] - x[j] * y[i]
            if isinstance(weight, (int, float, Fraction)) and not weight:
                continue
            for k, v in row.items():
                result[k] = result[k] + weight * (v if plain else float(v))
        return tuple(result)

    @_equation("EQ-LIE-ALG-001")
    def adjoint(self, x: Sequence[Any]) -> tuple[tuple[Any, ...], ...]:
        """Return the matrix of ``y -> [x, y]``.

        References:
            [EQ-LIE-ALG-001]. No other equation is evaluated.

        """
        one = [[1 if i == j else 0 for j in range(len(x))] for i in range(len(x))]
        return tuple(zip(*(self.bracket(x, e) for e in one), strict=True))

    # -- structure ---------------------------------------------------------

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def _products(self, first: Basis, second: Basis) -> Basis:
        """Return the span of all brackets of two subspaces.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        form = Echelon(self.dimension)
        for x in first:
            for y in second:
                form.add(exact.sparse(self.bracket(x, y)))
                if form.dimension == self.dimension:
                    return form.basis()
        return form.basis()

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def whole(self) -> Basis:
        """Return the unit vectors, the basis of the algebra itself.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        n = self.dimension
        return tuple(tuple(Fraction(i == j) for j in range(n)) for i in range(n))

    @_equation("EQ-LIE-ALG-002")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def derived_series(self) -> tuple[Basis, ...]:
        """Return ``g``, ``[g, g]``, ``[[g, g], [g, g]]``, ... until it stops falling.

        References:
            [EQ-LIE-ALG-002], [REF-DE-GRAAF-2000].

        """
        series = [self.whole()]
        while series[-1]:
            following = self._products(series[-1], series[-1])
            if len(following) == len(series[-1]):
                break
            series.append(following)
        return tuple(series)

    @_equation("EQ-LIE-ALG-002")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def lower_central_series(self) -> tuple[Basis, ...]:
        """Return ``g``, ``[g, g]``, ``[g, [g, g]]``, ... until it stops falling.

        References:
            [EQ-LIE-ALG-002], [REF-DE-GRAAF-2000].

        """
        series = [self.whole()]
        while series[-1]:
            following = self._products(self.whole(), series[-1])
            if len(following) == len(series[-1]):
                break
            series.append(following)
        return tuple(series)

    @property
    @_equation("EQ-LIE-ALG-002")
    def is_abelian(self) -> bool:
        """Say whether all brackets are zero.

        References:
            [EQ-LIE-ALG-002]. No other equation is evaluated.

        """
        return not self.table

    @property
    @_equation("EQ-LIE-ALG-002")
    def is_solvable(self) -> bool:
        """Say whether the derived series ends at zero.

        References:
            [EQ-LIE-ALG-002]. No other equation is evaluated.

        """
        return not self.derived_series()[-1]

    @property
    @_equation("EQ-LIE-ALG-002")
    def is_nilpotent(self) -> bool:
        """Say whether the lower central series ends at zero.

        References:
            [EQ-LIE-ALG-002]. No other equation is evaluated.

        """
        return not self.lower_central_series()[-1]

    @property
    @_equation("EQ-LIE-ALG-003")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def is_semisimple(self) -> bool:
        """Say whether there is no solvable ideal except zero (Cartan's criterion).

        References:
            [EQ-LIE-ALG-003], [REF-DE-GRAAF-2000].

        """
        return len(exact.spanned(self.killing_form(), self.dimension)) == self.dimension

    @property
    @_equation("EQ-LIE-ALG-002")
    def nilpotency_class(self) -> int | None:
        """Return the length of the lower central series, ``None`` if not nilpotent.

        References:
            [EQ-LIE-ALG-002]. No other equation is evaluated.

        """
        series = self.lower_central_series()
        return None if series[-1] else len(series) - 1

    @_equation("EQ-LIE-ALG-003")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def killing_form(self) -> ExactMatrix:
        """Return the matrix of ``K(x, y) = trace(ad x ad y)``.

        References:
            [EQ-LIE-ALG-003], [REF-DE-GRAAF-2000].

        """
        n = self.dimension
        result = [[_ZERO] * n for _ in range(n)]
        for i in range(n):
            for j in range(i, n):
                value = _ZERO
                for k in range(n):
                    for m, v in self._rows[j][k].items():
                        value += v * self._rows[i][m].get(k, _ZERO)
                result[i][j] = result[j][i] = value
        return tuple(tuple(row) for row in result)

    @_equation("EQ-LIE-ALG-003")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def signature(self) -> tuple[int, int, int]:
        """Return how many directions of the Killing form are positive, negative, zero.

        ``(0, n, 0)`` belongs to a compact group, for example the rotations.

        References:
            [EQ-LIE-ALG-003], [REF-DE-GRAAF-2000].

        """
        return form_signature(self.killing_form())

    @_equation("EQ-LIE-ALG-002")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def center(self) -> Basis:
        """Return the vectors that commute with all others.

        References:
            [EQ-LIE-ALG-002], [REF-DE-GRAAF-2000].

        """
        return self.centralizer(self.whole())

    @_equation("EQ-LIE-ALG-002")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def centralizer(self, vectors: Iterable[Sequence[Any]]) -> Basis:
        """Return the vectors that commute with the given ones.

        References:
            [EQ-LIE-ALG-002], [REF-DE-GRAAF-2000].

        """
        rows: list[Sparse] = []
        for y in vectors:
            columns = [self.bracket(e, _exact_vector(y)) for e in self.whole()]
            for k in range(self.dimension):
                rows.append({i: c[k] for i, c in enumerate(columns) if c[k]})
        return exact.null_space(rows, self.dimension)

    @_equation("EQ-LIE-ALG-002")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def normalizer(self, vectors: Iterable[Sequence[Any]]) -> Basis:
        """Return the vectors ``x`` with ``[x, v]`` in the span of the given ``v``.

        References:
            [EQ-LIE-ALG-002], [REF-DE-GRAAF-2000].

        """
        form = Echelon(self.dimension, vectors)
        rows: list[Sparse] = []
        for y in form.basis():
            columns = [
                form.reduced(exact.sparse(self.bracket(e, y))) for e in self.whole()
            ]
            for k in range(self.dimension):
                rows.append({i: c[k] for i, c in enumerate(columns) if k in c})
        return exact.null_space(rows, self.dimension)

    @_equation("EQ-LIE-ALG-003")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def radical(self) -> Basis:
        """Return the largest solvable ideal.

        It is the orthogonal space of ``[g, g]`` for the Killing form.

        References:
            [EQ-LIE-ALG-003], [REF-DE-GRAAF-2000].

        """
        form = self.killing_form()
        rows = [
            {
                i: value
                for i, column in enumerate(form)
                if (
                    value := sum((a * b for a, b in zip(column, y, strict=True)), _ZERO)
                )
            }
            for y in self._products(self.whole(), self.whole())
        ]
        return exact.null_space(rows, self.dimension)

    @_equation("EQ-LIE-ALG-003")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def nilradical(self) -> Basis:
        """Return the largest nilpotent ideal.

        These are the ``x`` of the radical with ``trace(ad x a) = 0`` for all ``a`` of
        the associative algebra that the matrices ``ad y`` of the radical generate.

        References:
            [EQ-LIE-ALG-003], [REF-DE-GRAAF-2000].

        """
        radical = self.radical()
        if not radical:
            return ()
        n = self.dimension
        operators = [_sparse_matrix(self.adjoint(x)) for x in radical]
        form = Echelon(n * n)
        waiting = list(operators)
        while waiting:
            matrix = waiting.pop()
            if form.add({i * n + j: v for (i, j), v in matrix.items()}):
                waiting += [_product(matrix, other) for other in operators]
        rows: list[Sparse] = []
        for element in form.rows.values():
            rows.append(
                {
                    i: value
                    for i, matrix in enumerate(operators)
                    if (
                        value := sum(
                            (
                                v * element.get(b * n + a, _ZERO)
                                for (a, b), v in matrix.items()
                            ),
                            _ZERO,
                        )
                    )
                }
            )
        weights = exact.null_space(rows, len(radical))
        return exact.spanned(
            (_combination(w, radical, n) for w in weights), self.dimension
        )

    @_equation("EQ-LIE-ALG-004")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def levi_decomposition(self) -> tuple[Basis, Basis]:
        """Return a semisimple subalgebra and the radical, which together span ``g``.

        The subalgebra is not unique; its type is.

        Returns:
            The basis of the subalgebra, with brackets that close without the radical,
            and the basis of the radical.

        References:
            [EQ-LIE-ALG-004], [REF-DE-GRAAF-2000].

        """
        radical = self.radical()
        n = self.dimension
        form = Echelon(n, radical)
        factor: list[Vector] = []
        for e in self.whole():
            if form.add(exact.sparse(e)):
                factor.append(e)
        if not radical or not factor:
            return tuple(factor), radical
        steps = [radical]
        while steps[-1]:
            steps.append(self._products(steps[-1], steps[-1]))
        constants = _quotient_constants(self, factor, radical)
        for larger, smaller in itertools.pairwise(steps):
            factor = _lifted(self, factor, constants, larger, smaller)
        return tuple(factor), radical

    @_equation("EQ-LIE-ALG-005")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def invariant_forms(self) -> tuple[ExactMatrix, ...]:
        """Return a basis of the symmetric ``B`` with ``B([x, y], z) = B(x, [y, z])``.

        References:
            [EQ-LIE-ALG-005], [REF-DE-GRAAF-2000].

        """
        n = self.dimension
        place = {}
        for i in range(n):
            for j in range(i, n):
                place[i, j] = place[j, i] = i * n + j
        rows: list[Sparse] = []
        for i, j, k in itertools.product(range(n), repeat=3):
            row: Sparse = {}
            for m, v in self._rows[i][j].items():
                row[place[m, k]] = row.get(place[m, k], _ZERO) + v
            for m, v in self._rows[j][k].items():
                row[place[i, m]] = row.get(place[i, m], _ZERO) - v
            if any(row.values()):
                rows.append(row)
        for i in range(n):
            for j in range(i):
                rows.append({i * n + j: Fraction(1)})
        return tuple(
            tuple(tuple(b[place[i, j]] for j in range(n)) for i in range(n))
            for b in exact.null_space(rows, n * n)
        )

    @_equation("EQ-LIE-ALG-005")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def has_invariant_metric(self) -> bool:
        """Say whether a positive definite form is invariant.

        This is so if and only if the algebra is the sum of its center and ``[g, g]``,
        and the Killing form is negative definite on ``[g, g]``. A group with such an
        algebra has a distance with ``d(a x b, a y b) = d(x, y)``; other groups have
        none.

        References:
            [EQ-LIE-ALG-005], [REF-DE-GRAAF-2000].

        """
        center = self.center()
        derived = self._products(self.whole(), self.whole())
        if len(center) + len(derived) != self.dimension:
            return False
        if Echelon(self.dimension, center + derived).dimension != self.dimension:
            return False
        form = self.killing_form()
        inner = [[_form_value(form, x, y) for y in derived] for x in derived]
        return not derived or form_signature(inner) == (0, len(derived), 0)

    @_equation("EQ-LIE-ALG-006")
    @_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
    def invariants(self, degree: int) -> tuple[dict[tuple[int, ...], Fraction], ...]:
        """Return the invariant polynomials of one degree on the dual space.

        ``P(m)`` is conserved by every Hamiltonian system on the dual space, whatever
        its energy is. For the rotations it is the square of the momentum.

        Args:
            degree: Degree of the polynomials.

        Returns:
            A basis; each polynomial maps the exponents of ``m_1, m_2, ...`` to numbers.

        Raises:
            ValueError: If the degree is not positive.

        References:
            [EQ-LIE-ALG-006], [REF-MARSDEN-RATIU-1999].

        """
        if degree < 1:
            raise ValueError("degree must be positive")
        n = self.dimension
        powers = [
            tuple(c.count(i) for i in range(n))
            for c in itertools.combinations_with_replacement(range(n), degree)
        ]
        place = {p: i for i, p in enumerate(powers)}
        rows: dict[tuple[int, int], Sparse] = {}
        for column, power in enumerate(powers):
            for j in range(n):
                if not power[j]:
                    continue
                for i in range(n):
                    for k, v in self._rows[i][j].items():
                        moved = list(power)
                        moved[j] -= 1
                        moved[k] += 1
                        row = rows.setdefault((i, place[tuple(moved)]), {})
                        row[column] = row.get(column, _ZERO) + power[j] * v
        return tuple(
            {p: v for p, v in zip(powers, b, strict=True) if v}
            for b in exact.null_space(rows.values(), len(powers))
        )

    @_equation("EQ-LIE-ALG-006")
    @_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
    def index(self) -> int:
        """Return the number of independent invariant functions on the dual space.

        This is the dimension minus the largest rank of the matrix ``sum_k c_ij^k m_k``.
        The rank is taken at rational points, so it is a lower bound that is attained
        except for points of an algebraic set of smaller dimension.

        References:
            [EQ-LIE-ALG-006], [REF-MARSDEN-RATIU-1999].

        """
        n = self.dimension
        best = 0
        for attempt in range(3):
            point = [
                Fraction((37 * (i + 1) ** 3 + 101 * attempt) % 211 + 1, i + 2)
                for i in range(n)
            ]
            rows = [
                [
                    sum((v * point[k] for k, v in self._rows[i][j].items()), _ZERO)
                    for j in range(n)
                ]
                for i in range(n)
            ]
            best = max(best, len(exact.spanned(rows, n)))
        return n - best

    @_equation("EQ-LIE-ALG-002")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def derivations(self) -> tuple[ExactMatrix, ...]:
        """Return a basis of the matrices ``D`` with ``D[x, y] = [Dx, y] + [x, Dy]``.

        References:
            [EQ-LIE-ALG-002], [REF-DE-GRAAF-2000].

        """
        n = self.dimension
        rows: list[Sparse] = []
        for i, j in itertools.combinations(range(n), 2):
            for k in range(n):
                row: Sparse = {}
                for m, v in self._rows[i][j].items():
                    row[k * n + m] = row.get(k * n + m, _ZERO) + v
                for m in range(n):
                    left = self._rows[m][j].get(k, _ZERO)
                    right = self._rows[i][m].get(k, _ZERO)
                    if left:
                        row[m * n + i] = row.get(m * n + i, _ZERO) - left
                    if right:
                        row[m * n + j] = row.get(m * n + j, _ZERO) - right
                if any(row.values()):
                    rows.append(row)
        return tuple(
            tuple(tuple(b[i * n : (i + 1) * n]) for i in range(n))
            for b in exact.null_space(rows, n * n)
        )

    # -- new algebras from old ones ----------------------------------------

    @_equation("EQ-LIE-ALG-001")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def subalgebra(
        self, vectors: Iterable[Sequence[Any]], names: Sequence[str] = ()
    ) -> LieAlgebra:
        """Return the smallest subalgebra that contains the given vectors.

        Its basis starts with the given vectors that are independent, followed by
        brackets of them.

        References:
            [EQ-LIE-ALG-001], [REF-DE-GRAAF-2000].

        """
        chosen = _closed(
            [_exact_vector(v) for v in vectors], self.bracket, self.dimension
        )
        if not chosen:
            raise ValueError("a Lie algebra needs at least one basis vector")
        wanted = tuple(names) or tuple(f"e{i + 1}" for i in range(len(chosen)))
        solver = _SpanCoordinates(chosen, self.dimension)
        table = {
            (i, j): solver.of(exact.sparse(self.bracket(chosen[i], chosen[j]))) or {}
            for i, j in itertools.combinations(range(len(chosen)), 2)
        }
        matrices = None
        if self.matrices is not None:
            matrices = tuple(_matrix_combination(v, self.matrices) for v in chosen)
        return LieAlgebra(wanted, table, matrices)

    @_equation("EQ-LIE-ALG-001")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def quotient(self, ideal: Iterable[Sequence[Any]]) -> LieAlgebra:
        """Return the algebra modulo an ideal.

        Raises:
            ValueError: If the vectors do not span an ideal or span everything.

        References:
            [EQ-LIE-ALG-001], [REF-DE-GRAAF-2000].

        """
        form = Echelon(self.dimension, ideal)
        for x in self.whole():
            for y in form.basis():
                if not form.contains(exact.sparse(self.bracket(x, y))):
                    raise ValueError("the vectors do not span an ideal")
        kept = [i for i in range(self.dimension) if i not in form.rows]
        if not kept:
            raise ValueError("the quotient is zero")
        place = {i: k for k, i in enumerate(kept)}
        table = {
            (place[i], place[j]): {
                place[k]: v for k, v in form.reduced(self._rows[i][j]).items()
            }
            for i, j in itertools.combinations(kept, 2)
        }
        return LieAlgebra(tuple(self.names[i] for i in kept), table)

    @_equation("EQ-LIE-ALG-001")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def changed_basis(
        self, vectors: Sequence[Sequence[Any]], names: Sequence[str] = ()
    ) -> LieAlgebra:
        """Return the same algebra in another basis.

        Raises:
            ValueError: If the vectors are not a basis.

        References:
            [EQ-LIE-ALG-001], [REF-DE-GRAAF-2000].

        """
        rows = [_exact_vector(v) for v in vectors]
        if len(rows) != self.dimension:
            raise ValueError("a basis needs as many vectors as the dimension")
        if Echelon(self.dimension, rows).dimension != self.dimension:
            raise ValueError("the vectors depend on each other")
        return self.subalgebra(rows, names or self.names)

    @_equation("EQ-LIE-ALG-001")
    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def direct_sum(self, other: LieAlgebra) -> LieAlgebra:
        """Return the sum of two algebras that commute with each other.

        Names that occur twice get a prime.

        References:
            [EQ-LIE-ALG-001], [REF-DE-GRAAF-2000].

        """
        n = self.dimension
        names = list(self.names)
        for name in other.names:
            while name in names:
                name += "'"
            names.append(name)
        table = dict(self.table)
        for (i, j), row in other.table.items():
            table[i + n, j + n] = {k + n: v for k, v in row.items()}
        return LieAlgebra(tuple(names), table)


@_equation("EQ-LIE-ALG-001")
@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def generated_algebra(
    matrices: Sequence[Sequence[Sequence[Any]]], *, largest: int | None = None
) -> LieAlgebra:
    """Return the smallest Lie algebra that contains the given matrices.

    The directions in which ``x' = (A_0 + u_1 A_1 + ... ) x`` can move are spanned by
    this algebra, so its dimension answers questions about control.

    Args:
        matrices: Square matrices of one size.
        largest: Largest dimension that is allowed. The default is the square of the
            size.

    Returns:
        The algebra, with its matrices. The basis starts with the given ones.

    Raises:
        ValueError: If all matrices are zero or the dimension becomes too large.

    References:
        [EQ-LIE-ALG-001], [REF-DE-GRAAF-2000].

    """
    if not matrices:
        raise ValueError("at least one matrix is needed")
    size = len(matrices[0])
    limit = size * size if largest is None else largest
    form = Echelon(size * size)
    chosen: list[dict[tuple[int, int], Fraction]] = []
    waiting = [_sparse_matrix(m, size) for m in matrices]
    while waiting:
        matrix = waiting.pop(0)
        if not form.add({i * size + j: v for (i, j), v in matrix.items()}):
            continue
        if form.dimension > limit:
            raise ValueError(f"the algebra has more than {limit} dimensions")
        waiting += [_commutator(other, matrix) for other in chosen]
        chosen.append(matrix)
    if not chosen:
        raise ValueError("all matrices are zero")
    return LieAlgebra.from_matrices(
        [
            [[m.get((i, j), _ZERO) for j in range(size)] for i in range(size)]
            for m in chosen
        ]
    )


# --------------------------------------------------------------------------
# Small helpers with exact matrices.


SparseMatrix = dict[tuple[int, int], Fraction]


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _exact_vector(vector: Sequence[Any]) -> Vector:
    """Return a vector of fractions.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    return tuple(exact.fraction_of(v, "coordinate") for v in vector)


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _exact_matrix(matrix: Sequence[Sequence[Any]]) -> ExactMatrix:
    """Return a matrix of fractions.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    return tuple(tuple(exact.fraction_of(v) for v in row) for row in matrix)


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _sparse_matrix(matrix: Sequence[Sequence[Any]], size: int = 0) -> SparseMatrix:
    """Return the entries that are not zero, and check the size.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    size = size or len(matrix)
    if len(matrix) != size or any(len(row) != size for row in matrix):
        raise ValueError("the matrices must be square and of one size")
    return {
        (i, j): exact.fraction_of(v)
        for i, row in enumerate(matrix)
        for j, v in enumerate(row)
        if v
    }


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _product(a: SparseMatrix, b: SparseMatrix) -> SparseMatrix:
    """Return the product of two matrices.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    rows: dict[int, list[tuple[int, Fraction]]] = {}
    for (i, j), v in b.items():
        rows.setdefault(i, []).append((j, v))
    result: SparseMatrix = {}
    for (i, k), v in a.items():
        for j, w in rows.get(k, ()):
            result[i, j] = result.get((i, j), _ZERO) + v * w
    return {p: v for p, v in result.items() if v}


@_equation("EQ-LIE-ALG-001")
def _commutator(a: SparseMatrix, b: SparseMatrix) -> SparseMatrix:
    """Return ``a b - b a``.

    References:
        [EQ-LIE-ALG-001]. No other equation is evaluated.

    """
    result = _product(a, b)
    for p, v in _product(b, a).items():
        result[p] = result.get(p, _ZERO) - v
    return {p: v for p, v in result.items() if v}


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _combination(weights: Vector, vectors: Basis, size: int) -> list[Fraction]:
    """Return a linear combination of vectors.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    result = [_ZERO] * size
    for w, vector in zip(weights, vectors, strict=True):
        if w:
            result = [r + w * v for r, v in zip(result, vector, strict=True)]
    return result


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _matrix_combination(
    weights: Vector, matrices: Sequence[ExactMatrix]
) -> ExactMatrix:
    """Return a linear combination of matrices.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    size = len(matrices[0])
    used = [(w, m) for w, m in zip(weights, matrices, strict=True) if w]
    return tuple(
        tuple(sum((w * m[i][j] for w, m in used), _ZERO) for j in range(size))
        for i in range(size)
    )


@_equation("EQ-LIE-ALG-003")
def _form_value(form: ExactMatrix, x: Vector, y: Vector) -> Fraction:
    """Return ``x' form y``.

    References:
        [EQ-LIE-ALG-003]. No other equation is evaluated.

    """
    total = _ZERO
    for a, row in zip(x, form, strict=True):
        if a:
            total += a * sum((r * b for r, b in zip(row, y, strict=True) if b), _ZERO)
    return total


@_equation("EQ-LIE-ALG-003")
@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def form_signature(form: Sequence[Sequence[Fraction]]) -> tuple[int, int, int]:
    """Return the numbers of positive, negative and zero squares of a symmetric form.

    References:
        [EQ-LIE-ALG-003], [REF-DE-GRAAF-2000].

    """
    rows = [list(row) for row in form]
    n = len(rows)
    left = list(range(n))
    positive = negative = 0
    while left:
        pivot = next((i for i in left if rows[i][i]), None)
        if pivot is None:
            pair = next(
                ((i, j) for i in left for j in left if i < j and rows[i][j]), None
            )
            if pair is None:
                break
            # A zero diagonal: add the second basis vector to the first one.
            i, j = pair
            for k in range(n):
                rows[i][k] += rows[j][k]
            for k in range(n):
                rows[k][i] += rows[k][j]
            pivot = i
        value = rows[pivot][pivot]
        positive += value > 0
        negative += value < 0
        left.remove(pivot)
        for i in left:
            factor = rows[i][pivot] / value
            if factor:
                for k in left:
                    rows[i][k] -= factor * rows[pivot][k]
    return positive, negative, n - positive - negative


@_equation("EQ-LIE-ALG-001")
def _closed(vectors: Sequence[Vector], bracket: Any, size: int) -> list[Vector]:
    """Return a basis of the smallest space with the vectors and all their brackets.

    References:
        [EQ-LIE-ALG-001]. No other equation is evaluated.

    """
    form = Echelon(size)
    chosen: list[Vector] = []
    waiting = list(vectors)
    while waiting:
        vector = waiting.pop(0)
        if form.add(exact.sparse(vector)):
            waiting += [bracket(other, vector) for other in chosen]
            chosen.append(vector)
    return chosen


class _SpanCoordinates:
    """Coordinates with respect to independent vectors that are not reduced.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def __init__(self, vectors: Sequence[Sequence[Any]], size: int) -> None:
        """Reduce the vectors and keep how the reduced ones are combined.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        self.size = size
        self._form = Echelon(size + len(vectors))
        for i, vector in enumerate(vectors):
            self._form.add({**exact.sparse(vector), size + i: Fraction(1)})
        if any(pivot >= size for pivot in self._form.rows):
            raise ValueError("the vectors depend on each other")

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def of(self, vector: Sparse) -> Sparse | None:
        """Return the coordinates that are not zero, ``None`` outside the span.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        rest = self._form.reduced(vector)
        if any(i < self.size for i in rest):
            return None
        return {i - self.size: -v for i, v in rest.items()}


class _Coordinates(_SpanCoordinates):
    """Coordinates of matrices with respect to independent matrices.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def __init__(self, matrices: Sequence[SparseMatrix], size: int) -> None:
        """Take the matrices as vectors.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        self._edge = size
        super().__init__([self._row(m) for m in matrices], size * size)

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def _row(self, matrix: SparseMatrix) -> list[Fraction]:
        """Return all entries of a matrix, row after row.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        row = [_ZERO] * (self._edge * self._edge)
        for (i, j), v in matrix.items():
            row[i * self._edge + j] = v
        return row

    @_source("REF-DE-GRAAF-2000", where=None, relation="background")
    def of(self, vector: Any) -> Sparse | None:
        """Return the coordinates of a matrix, ``None`` outside the span.

        References:
            [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

        """
        return super().of({i * self._edge + j: v for (i, j), v in vector.items()})


@_equation("EQ-LIE-ALG-004")
def _quotient_constants(
    algebra: LieAlgebra, factor: Sequence[Vector], radical: Basis
) -> dict[tuple[int, int], Sparse]:
    """Return the brackets of vectors that complete the radical, modulo the radical.

    References:
        [EQ-LIE-ALG-004]. No other equation is evaluated.

    """
    solver = _SpanCoordinates((*factor, *radical), algebra.dimension)
    count = len(factor)
    table = {}
    for i, j in itertools.combinations(range(count), 2):
        found = solver.of(exact.sparse(algebra.bracket(factor[i], factor[j]))) or {}
        table[i, j] = {k: v for k, v in found.items() if k < count}
    return table


@_equation("EQ-LIE-ALG-004")
def _lifted(
    algebra: LieAlgebra,
    factor: Sequence[Vector],
    constants: Mapping[tuple[int, int], Sparse],
    larger: Basis,
    smaller: Basis,
) -> list[Vector]:
    """Correct the vectors by elements of ``larger`` so that they close mod ``smaller``.

    References:
        [EQ-LIE-ALG-004]. No other equation is evaluated.

    """
    n = algebra.dimension
    inner = Echelon(n, smaller)
    steps = []
    trial = Echelon(n, smaller)
    for v in larger:
        if trial.add(exact.sparse(v)):
            steps.append(v)
    width = len(steps)
    moved = [
        [inner.reduced(exact.sparse(algebra.bracket(x, v))) for v in steps]
        for x in factor
    ]
    plain = [inner.reduced(exact.sparse(v)) for v in steps]
    equations: list[tuple[Sparse, Fraction]] = []
    for (i, j), row in constants.items():
        gap = list(algebra.bracket(factor[i], factor[j]))
        for k, c in row.items():
            gap = [g - c * f for g, f in zip(gap, factor[k], strict=True)]
        rest = inner.reduced(exact.sparse(gap))
        for place in range(n):
            entries: Sparse = {}
            for s in range(width):
                for index, value in (
                    (j * width + s, moved[i][s].get(place, _ZERO)),
                    (i * width + s, -moved[j][s].get(place, _ZERO)),
                    *(
                        (k * width + s, -c * plain[s].get(place, _ZERO))
                        for k, c in row.items()
                    ),
                ):
                    if value:
                        entries[index] = entries.get(index, _ZERO) + value
            target = -rest.get(place, _ZERO)
            if target or any(entries.values()):
                equations.append(({k: v for k, v in entries.items() if v}, target))
    solution = exact.solved(equations, len(factor) * width)
    if solution is None:  # pragma: no cover - excluded by the lemma of Whitehead
        raise ArithmeticError("no semisimple complement was found")
    return [
        tuple(
            a + b
            for a, b in zip(
                x,
                _combination(solution[i * width : (i + 1) * width], tuple(steps), n),
                strict=True,
            )
        )
        for i, x in enumerate(factor)
    ]
