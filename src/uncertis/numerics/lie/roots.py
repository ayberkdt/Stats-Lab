"""Roots, Cartan matrix and type of the semisimple part of a Lie algebra.

The simple Lie algebras over the complex numbers are known: four series ``A``, ``B``,
``C``, ``D`` and five exceptions. The type decides, for example, on which spaces a
group moves every point to every other one. The way from the brackets to the type has
an exact part, the Cartan subalgebra, and a numerical part, the eigenvalues of its
matrices. The numbers that come out must be integers, and the root system that belongs
to them must have the right number of roots. Both are checked ([EQ-LIE-ROOT-001]).

Main entry points:
    ``cartan_subalgebra``: a nilpotent subalgebra that is its own normalizer.
    ``root_system``: roots, Cartan matrix and type of a semisimple algebra.
    ``classify``: Levi factor and radical of any algebra in one record.
    ``familiar_name``: the usual name where these invariants decide it.

Assumptions:
    The algebra has at most some hundred dimensions.

Common pitfalls:
    - The type belongs to the algebra over the complex numbers. ``so(3)`` and ``sl(2)``
      are both ``A1``; the signature of the Killing form tells them apart.

References:
    [EQ-LIE-ROOT-001], [EQ-LIE-ALG-004], [REF-DE-GRAAF-2000], [REF-HALL-2015].

"""

from __future__ import annotations

import itertools
import random
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.lie.algebra import LieAlgebra
from uncertis.numerics.linalg import _subspaces as exact
from uncertis.numerics.linalg import eigen_nonsymmetric
from uncertis.numerics.linalg._subspaces import Basis, Echelon

__all__ = [
    "Classification",
    "RootSystem",
    "cartan_subalgebra",
    "classify",
    "familiar_name",
    "root_system",
]

# The numbers of the Cartan matrix must be this close to integers.
_INTEGER_TOLERANCE = 1e-5
_ATTEMPTS = 20

#: Real semisimple algebras that their complex type and the number of positive and
#: negative squares of the Killing form decide.
_REAL_FORMS = {
    (("A1",), 0, 3): "so(3)",
    (("A1",), 2, 1): "sl(2)",
    (("A1", "A1"), 0, 6): "so(4)",
    (("A1", "A1"), 2, 4): "so(3) + sl(2)",
    (("A1", "A1"), 3, 3): "so(3,1)",
    (("A1", "A1"), 4, 2): "so(2,2)",
    (("A1", "A1", "A1"), 0, 9): "so(3) + so(4)",
    (("A2",), 0, 8): "su(3)",
    (("A2",), 4, 4): "su(2,1)",
    (("A2",), 5, 3): "sl(3)",
    (("B2",), 0, 10): "so(5)",
    (("B2",), 4, 6): "so(4,1)",
    (("B2",), 6, 4): "so(3,2)",
    (("A3",), 0, 15): "so(6)",
    (("A3",), 5, 10): "so(5,1)",
    (("A3",), 6, 9): "su(3,1)",
    (("A3",), 8, 7): "so(4,2)",
    (("A3",), 9, 6): "so(3,3)",
}


@dataclass(frozen=True)
class RootSystem:
    """The roots of a semisimple Lie algebra.

    Args:
        cartan_matrix: ``2 (a_i, a_j) / (a_j, a_j)`` of the simple roots.
        positive_roots: Coordinates of the positive roots in the simple roots.
        type: The names of the simple parts, for example ``("A1", "A1")``.
        deviation: Largest distance of a computed entry of the matrix to an integer.

    References:
        [EQ-LIE-ROOT-001], [REF-HALL-2015].

    """

    cartan_matrix: tuple[tuple[int, ...], ...]
    positive_roots: tuple[tuple[int, ...], ...]
    type: tuple[str, ...]
    deviation: float

    @property
    @_equation("EQ-LIE-ROOT-001")
    def rank(self) -> int:
        """Return the dimension of the Cartan subalgebra.

        References:
            [EQ-LIE-ROOT-001]. No other equation is evaluated.

        """
        return len(self.cartan_matrix)

    @property
    @_equation("EQ-LIE-ROOT-001")
    def dimension(self) -> int:
        """Return the dimension of the algebra with these roots.

        References:
            [EQ-LIE-ROOT-001]. No other equation is evaluated.

        """
        return self.rank + 2 * len(self.positive_roots)

    @_equation("EQ-LIE-ROOT-002")
    @_source("REF-HALL-2015", where=None, relation="background")
    def representation_dimension(self, weight: Sequence[int]) -> int:
        """Return the dimension of the irreducible representation with a highest weight.

        Args:
            weight: One integer that is not negative for each simple root.

        Raises:
            ValueError: If the numbers do not fit.

        References:
            [EQ-LIE-ROOT-002], [REF-HALL-2015].

        """
        if len(weight) != self.rank or any(w < 0 or w != int(w) for w in weight):
            raise ValueError("one integer of at least zero is needed for each root")
        lengths = _squared_lengths(self.cartan_matrix)
        result = Fraction(1)
        for root in self.positive_roots:
            below = sum(
                (c * s for c, s in zip(root, lengths, strict=True)), Fraction(0)
            )
            above = sum(
                (c * s * w for c, s, w in zip(root, lengths, weight, strict=True)),
                Fraction(0),
            )
            result *= (above + below) / below
        return int(result)


@dataclass(frozen=True)
class Classification:
    """The parts of a Lie algebra.

    Args:
        dimension: Dimension of the algebra.
        type: Types of the simple parts of the Levi factor.
        radical: Dimension of the radical.
        nilradical: Dimension of the nilradical.
        radical_kind: ``"zero"``, ``"abelian"``, ``"nilpotent"`` or ``"solvable"``.
        signature: Positive, negative and zero squares of the Killing form.
        invariant_metric: Whether a group with this algebra has a distance that does not
            change under multiplication from both sides.

    References:
        [EQ-LIE-ALG-004], [REF-DE-GRAAF-2000].

    """

    dimension: int
    type: tuple[str, ...]
    radical: int
    nilradical: int
    radical_kind: str
    signature: tuple[int, int, int]
    invariant_metric: bool


@_equation("EQ-LIE-ROOT-001")
@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def cartan_subalgebra(algebra: LieAlgebra) -> Basis:
    """Return a nilpotent subalgebra that is its own normalizer.

    The vectors that a power of ``ad x`` sends to zero form such a subalgebra for almost
    every ``x``. Both properties are checked exactly.

    Raises:
        ArithmeticError: If no fitting ``x`` was found.

    References:
        [EQ-LIE-ROOT-001], [REF-DE-GRAAF-2000].

    """
    n = algebra.dimension
    generator = random.Random(1)
    for attempt in range(_ATTEMPTS):
        bound = 2 + attempt
        x = [Fraction(generator.randint(-bound, bound)) for _ in range(n)]
        if not any(x):
            continue
        rows = [exact.sparse(row) for row in algebra.adjoint(x)]
        kernel = exact.null_space(rows, n)
        while True:
            # The next larger null space: all y with [x, y] in the present one.
            form = Echelon(n, kernel)
            columns = [
                form.reduced(exact.sparse(c))
                for c in zip(*algebra.adjoint(x), strict=True)
            ]
            larger = exact.null_space(
                [{i: c[k] for i, c in enumerate(columns) if k in c} for k in range(n)],
                n,
            )
            if len(larger) == len(kernel):
                break
            kernel = larger
        if algebra.normalizer(kernel) != kernel:
            continue
        if algebra.subalgebra(kernel).is_nilpotent:
            return kernel
    raise ArithmeticError("no Cartan subalgebra was found")


@_equation("EQ-LIE-ROOT-001")
@_source("REF-DE-GRAAF-2000", where=None, relation="background")
@_source("REF-HALL-2015", where=None, relation="background")
def root_system(algebra: LieAlgebra) -> RootSystem:
    """Return the roots of a semisimple Lie algebra.

    Raises:
        ValueError: If the algebra is not semisimple. Take the first part of
            :meth:`LieAlgebra.levi_decomposition` then.
        ArithmeticError: If the computed numbers do not fit to a root system.

    References:
        [EQ-LIE-ROOT-001], [REF-DE-GRAAF-2000], [REF-HALL-2015].

    """
    if not algebra.is_semisimple:
        raise ValueError("only semisimple algebras have a root system")
    cartan = cartan_subalgebra(algebra)
    generator = random.Random(2)
    problem = "no attempt"
    for _ in range(_ATTEMPTS):
        weights = [generator.randint(1, 99) for _ in cartan]
        try:
            return _roots_along(algebra, cartan, weights)
        except ArithmeticError as error:
            problem = str(error)
    raise ArithmeticError(problem)


@_equation("EQ-LIE-ALG-004")
@_equation("EQ-LIE-ROOT-001")
@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def classify(algebra: LieAlgebra) -> Classification:
    """Return the type of the Levi factor and the size of the radical.

    References:
        [EQ-LIE-ALG-004], [EQ-LIE-ROOT-001], [REF-DE-GRAAF-2000].

    """
    factor, radical = algebra.levi_decomposition()
    names: tuple[str, ...] = ()
    if factor:
        names = root_system(algebra.subalgebra(factor)).type
    kind = "zero"
    if radical:
        part = algebra.subalgebra(radical)
        kind = "solvable"
        if part.is_abelian:
            kind = "abelian"
        elif part.is_nilpotent:
            kind = "nilpotent"
    return Classification(
        algebra.dimension,
        names,
        len(radical),
        len(algebra.nilradical()),
        kind,
        algebra.signature(),
        algebra.has_invariant_metric(),
    )


@_equation("EQ-LIE-ALG-004")
@_source("REF-HALL-2015", where=None, relation="background")
def familiar_name(algebra: LieAlgebra) -> str:
    """Return the usual name of a Lie algebra, or a description of its parts.

    A name is returned only if the invariants of :func:`classify` and the center decide
    the algebra over the real numbers: for the semisimple algebras of a table up to
    dimension 15, for these with a center (``"so(3) + R"``), and for ``se(2)``,
    ``e(1,1)`` (motions of the plane with a time axis), ``se(3)``, ``se_2(3)``, the
    algebras of Heisenberg and vectors that commute. All others are described, for
    example as ``"so(3) with a solvable radical of dimension 4"``.

    References:
        [EQ-LIE-ALG-004], [REF-HALL-2015].

    """
    parts = classify(algebra)
    positive, negative, _ = parts.signature
    center = len(algebra.center())
    if not parts.type:
        if algebra.is_abelian:
            return "R" if algebra.dimension == 1 else f"R^{algebra.dimension}"
        if algebra.nilpotency_class == 2 and center == 1:
            return f"heis({(algebra.dimension - 1) // 2})"
        turn = _turn_of_the_plane(algebra)
        if turn:
            return "se(2)" if turn > 0 else "e(1,1)"
        return f"{parts.radical_kind}, dimension {algebra.dimension}"
    levi = parts
    if parts.radical and center != parts.radical:
        # The Killing form of the whole algebra mixes both parts.
        levi = classify(algebra.subalgebra(algebra.levi_decomposition()[0]))
        positive, negative, _ = levi.signature
    name = _REAL_FORMS.get(
        (parts.type, positive, negative), f"type {' + '.join(parts.type)}"
    )
    if not parts.radical:
        return name
    if center == parts.radical:
        return f"{name} + R" if center == 1 else f"{name} + R^{center}"
    if name == "so(3)" and center == 0 and parts.radical_kind == "abelian":
        known = {3: "se(3)", 6: "se_2(3)"}
        if parts.radical in known:
            return known[parts.radical]
    article = "an" if parts.radical_kind == "abelian" else "a"
    return (
        f"{name} with {article} {parts.radical_kind} radical of dimension "
        f"{parts.radical}"
    )


@_equation("EQ-LIE-ALG-004")
def _turn_of_the_plane(algebra: LieAlgebra) -> int:
    """Return how a vector acts on two commuting ones in an algebra of dimension three.

    Returns:
        The sign of the determinant of the action if its trace is zero: positive for
        turns, negative for changes of a moving frame. Zero for all other algebras.

    References:
        [EQ-LIE-ALG-004]. The matrix of ``ad x`` on the derived algebra.

    """
    if algebra.dimension != 3:
        return 0
    plane = algebra.derived_series()[1]
    if len(plane) != 2 or any(algebra.bracket(*plane)):
        return 0
    form = Echelon(3, plane)
    other = next(
        unit
        for unit in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
        if not form.contains(exact.sparse(unit))
    )
    first, second = (
        form.coordinates(exact.sparse(algebra.bracket(other, v))) for v in plane
    )
    if first is None or second is None:
        return 0
    determinant = first[0] * second[1] - first[1] * second[0]
    if first[0] + second[1]:
        return 0
    return (determinant > 0) - (determinant < 0)


@_equation("EQ-LIE-ROOT-001")
@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _roots_along(
    algebra: LieAlgebra, cartan: Basis, weights: Sequence[int]
) -> RootSystem:
    """Return the root system from the eigenvectors of one element.

    References:
        [EQ-LIE-ROOT-001], [REF-DE-GRAAF-2000].

    """
    n, rank = algebra.dimension, len(cartan)
    matrices = [[[float(v) for v in row] for row in algebra.adjoint(h)] for h in cartan]
    mixed = [
        [
            sum(w * m[i][j] for w, m in zip(weights, matrices, strict=True))
            for j in range(n)
        ]
        for i in range(n)
    ]
    values, vectors = eigen_nonsymmetric(mixed)
    order = sorted(range(n), key=lambda i: abs(values[i]))
    size = abs(values[order[-1]])
    if n > rank and abs(values[order[rank]]) < 1e-6 * size:
        raise ArithmeticError("the element lies on a wall between two chambers")
    roots = [[_quotient(m, vectors[i]) for m in matrices] for i in order[rank:]]
    gram = _dual_products(algebra, cartan, roots)
    level = [_level(i) for i in range(len(roots))]
    height = [sum(a * b for a, b in zip(row, level, strict=True)) for row in gram]
    simple: list[int] = []
    for i in sorted((i for i, h in enumerate(height) if h > 0), key=height.__getitem__):
        if all(gram[i][s] <= 0.25 * gram[s][s] for s in simple):
            simple.append(i)
    if len(simple) != rank:
        raise ArithmeticError("the number of simple roots does not fit")
    deviation = 0.0
    cartan_matrix = []
    for i in simple:
        row = []
        for j in simple:
            value = 2.0 * gram[i][j] / gram[j][j]
            row.append(round(value))
            deviation = max(deviation, abs(value - round(value)))
        cartan_matrix.append(tuple(row))
    if deviation > _INTEGER_TOLERANCE:
        raise ArithmeticError("the Cartan matrix has no integer entries")
    positive = _positive_roots(cartan_matrix, n)
    if rank + 2 * len(positive) != n:
        raise ArithmeticError("the number of roots does not fit to the dimension")
    return RootSystem(
        tuple(cartan_matrix), positive, _type_of(cartan_matrix), deviation
    )


@_source("REF-DE-GRAAF-2000", where=None, relation="background")
def _level(i: int) -> float:
    """Return numbers without a simple relation, to order the roots.

    References:
        [REF-DE-GRAAF-2000]. No numbered equation is evaluated.

    """
    return ((i + 1) * 0.6180339887498949) % 1.0 - 0.5


@_equation("EQ-LIE-ROOT-001")
def _quotient(matrix: Sequence[Sequence[float]], vector: Sequence[complex]) -> complex:
    """Return ``v* M v / v* v``.

    References:
        [EQ-LIE-ROOT-001]. No other equation is evaluated.

    """
    top = 0j
    for a, row in zip(vector, matrix, strict=True):
        top += complex(a).conjugate() * sum(
            r * b for r, b in zip(row, vector, strict=True)
        )
    return top / sum(abs(a) ** 2 for a in vector)


@_equation("EQ-LIE-ROOT-001")
def _dual_products(
    algebra: LieAlgebra, cartan: Basis, roots: Sequence[Sequence[complex]]
) -> list[list[float]]:
    """Return the inner products of the roots from the Killing form.

    References:
        [EQ-LIE-ROOT-001]. No other equation is evaluated.

    """
    form = algebra.killing_form()
    rank = len(cartan)
    rows: list[tuple[dict[int, Fraction], Fraction]] = []
    small = [
        [
            sum(
                (
                    x[i] * form[i][j] * y[j]
                    for i in range(len(x))
                    if x[i]
                    for j in range(len(y))
                    if y[j]
                ),
                Fraction(0),
            )
            for y in cartan
        ]
        for x in cartan
    ]
    inverse = []
    for k in range(rank):
        rows = [
            ({j: v for j, v in enumerate(small[i]) if v}, Fraction(i == k))
            for i in range(rank)
        ]
        solution = exact.solved(rows, rank)
        if solution is None:  # pragma: no cover - the form is not singular
            raise ArithmeticError("the Killing form is singular on the subalgebra")
        inverse.append([float(v) for v in solution])
    raised = [
        [sum(r[i] * inverse[i][j] for i in range(rank)) for j in range(rank)]
        for r in roots
    ]
    products: list[list[Any]] = [
        [sum(a * b for a, b in zip(r, s, strict=True)) for s in roots] for r in raised
    ]
    return [[complex(v).real for v in row] for row in products]


@_equation("EQ-LIE-ROOT-001")
@_source("REF-HALL-2015", where=None, relation="background")
def _positive_roots(
    matrix: Sequence[Sequence[int]], limit: int
) -> tuple[tuple[int, ...], ...]:
    """Return all positive roots that belong to a Cartan matrix.

    A root ``b`` can be extended by the simple root ``a_i`` if the string through ``b``
    has more members below than ``2 (b, a_i) / (a_i, a_i)`` says.

    References:
        [EQ-LIE-ROOT-001], [REF-HALL-2015].

    """
    rank = len(matrix)
    unit = [tuple(int(i == j) for j in range(rank)) for i in range(rank)]
    found = set(unit)
    layer = list(unit)
    while layer:
        following = set()
        for root in layer:
            for i in range(rank):
                pairing = sum(root[k] * matrix[k][i] for k in range(rank))
                below = 0
                moved = list(root)
                while True:
                    moved[i] -= 1
                    if tuple(moved) not in found:
                        break
                    below += 1
                if below > pairing:
                    longer = list(root)
                    longer[i] += 1
                    following.add(tuple(longer))
        found |= following
        layer = sorted(following)
        if len(found) > limit:
            raise ArithmeticError("the Cartan matrix belongs to no finite system")
    return tuple(sorted(found, key=lambda r: (sum(r), r)))


@_equation("EQ-LIE-ROOT-001")
def _squared_lengths(matrix: Sequence[Sequence[int]]) -> list[Fraction]:
    """Return the squares of the lengths of the simple roots, one per part free.

    References:
        [EQ-LIE-ROOT-001]. No other equation is evaluated.

    """
    rank = len(matrix)
    lengths: list[Fraction | None] = [None] * rank
    for start in range(rank):
        if lengths[start] is not None:
            continue
        lengths[start] = Fraction(1)
        waiting = [start]
        while waiting:
            i = waiting.pop()
            known = lengths[i] or Fraction(1)
            for j in range(rank):
                if matrix[i][j] and lengths[j] is None:
                    lengths[j] = known * Fraction(matrix[j][i], matrix[i][j])
                    waiting.append(j)
    return [v or Fraction(1) for v in lengths]


@_source("REF-HALL-2015", where=None, relation="background")
def _type_of(matrix: Sequence[Sequence[int]]) -> tuple[str, ...]:
    """Return the names of the connected parts of a Cartan matrix.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    rank = len(matrix)
    seen: set[int] = set()
    names = []
    lengths = _squared_lengths(matrix)
    for start in range(rank):
        if start in seen:
            continue
        part = {start}
        waiting = [start]
        while waiting:
            i = waiting.pop()
            for j in range(rank):
                if i != j and matrix[i][j] and j not in part:
                    part.add(j)
                    waiting.append(j)
        seen |= part
        names.append(_simple_type(matrix, sorted(part), lengths))
    return tuple(sorted(names))


@_source("REF-HALL-2015", where=None, relation="background")
def _simple_type(
    matrix: Sequence[Sequence[int]], part: Sequence[int], lengths: Sequence[Fraction]
) -> str:
    """Return the name of one connected diagram.

    References:
        [REF-HALL-2015]. No numbered equation is evaluated.

    """
    count = len(part)
    bonds = {
        (i, j): matrix[i][j] * matrix[j][i]
        for i, j in itertools.combinations(part, 2)
        if matrix[i][j]
    }
    strongest = max(bonds.values(), default=1)
    if strongest == 3:
        return "G2"
    if strongest == 2:
        i, j = next(pair for pair, value in bonds.items() if value == 2)
        ends = {i: 0, j: 0}
        for pair in bonds:
            for node in pair:
                if node in ends:
                    ends[node] += 1
        if min(ends.values()) == 2:
            return "F4"
        longest = max(lengths[k] for k in part)
        short = sum(lengths[k] < longest for k in part)
        return f"B{count}" if short == 1 else f"C{count}"
    degrees = {k: sum(k in pair for pair in bonds) for k in part}
    branch = next((k for k, d in degrees.items() if d == 3), None)
    if branch is None:
        return f"A{count}"
    arms = []
    for start in part:
        if start != branch and matrix[start][branch]:
            length, last, here = 1, branch, start
            while True:
                onward = [k for k in part if k not in (last, here) and matrix[here][k]]
                if not onward:
                    break
                last, here = here, onward[0]
                length += 1
            arms.append(length)
    return f"D{count}" if sorted(arms)[1] == 1 else f"E{count}"
