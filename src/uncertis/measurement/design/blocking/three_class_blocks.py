"""Partially balanced incomplete blocks with three associate classes.

:mod:`uncertis.measurement.design.blocking.partially_balanced_blocks` handles group
divisible designs, whose association scheme has two classes. This module adds schemes
with three classes and the designs that are partially balanced on them:

* two association schemes on ``v`` treatments, the rectangular scheme of the
  ``m x n`` grid (same row, same column, neither) and the cubic scheme of the
  ``s x s x s`` cube (one, two or three coordinates differ). Each is stored
  as its class matrix, its valencies and the eigenvalues of its association
  matrices on the three nontrivial common eigenspaces
  [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141];
* the scheme axioms, decided from the association matrices: every product
  ``A_i A_j`` must be a combination of the ``A_k`` with integer coefficients
  ``p^k_ij`` (the number of ``z`` that are ``i``-th associates of ``x`` and
  ``j``-th associates of ``y`` for a pair ``(x, y)`` of class ``k``), found
  here by matrix products [EQ-MEAS-DOE-140];
* the check that a list of blocks is partially balanced on a scheme: equal
  block size and replication, and one concurrence for every class, with a
  pair whose concurrence differs from the most common one of its class named
  when a class has two values [EQ-MEAS-DOE-142];
* for such a design, the three nonzero eigenvalues of the information matrix
  from the eigenvalues of the scheme, the three efficiency factors and the
  variance of an elementary contrast of each class, in exact rational
  arithmetic [EQ-MEAS-DOE-143], [EQ-MEAS-DOE-144];
* product constructions: a rectangular design from two block designs, one on
  the rows and one on the columns, and a cubic design from one block design
  used on all three coordinates [EQ-MEAS-DOE-145].

What is derived here: the intersection numbers of the rectangular scheme
(Kronecker products of the one-dimensional relations), the eigenvalues of the
rectangular scheme and of the information matrix, the idempotent form of the
projection of an elementary contrast on an eigenspace, the efficiency
factors and the contrast variances, and the
concurrences of a product design. What is classical and was not read: the
Bose-Mesner algebra of a commutative association scheme, the Krawtchouk form
of the eigenvalues of the Hamming scheme (the cubic scheme), and the notion of
a partially balanced incomplete block design. No source was read for this
module; every formula is checked in
``tests/test_design_three_class_blocks.py`` by a route that does not use the
formula: the intersection numbers by a count over all triples, the
eigenstructure by idempotents built from the stored eigenvalues and compared
with the class matrices, the efficiency factors by Jacobi eigenvalues of the
dense information matrix of
:func:`uncertis.measurement.design.ibd_information_matrix`, the contrast variances by a
generalized inverse of that matrix, and the intrablock analysis of
:func:`uncertis.measurement.design.analyze_ibd_intrablock` by the same variances.

Assumptions:
    Blocks have one size ``k`` and every treatment is replicated ``r`` times
    (a regular graph design; blocks of unequal size are refused), treatments
    are the integers ``0 .. v - 1``, and the information matrix is
    ``C = r I - N N' / k``. The treatment index is ``i n + j`` for the cell
    ``(i, j)`` of the rectangular scheme and ``(x s + y) s + z`` for the
    cubic one. All eigenvalues and efficiency factors are computed in exact
    rational arithmetic, so a vanishing factor (a disconnected design) is
    decided exactly and no tolerance is involved.

Common pitfalls:
    - The three efficiency factors differ; no single factor describes the
      design, and the smallest one belongs to the contrasts that matter most.
    - A factor of zero does not make every contrast inestimable: a pair whose
      difference has no component in that eigenspace (for the rectangular
      scheme, a pair in one row when only the row contrasts have no
      information) keeps a finite variance, and the module reports it.
    - Partial balance on a scheme is a statement about the concurrences of
      the labelled treatments; the same blocks with relabelled treatments can
      fail the check.

References:
    [REF-MONTGOMERY-2017], [EQ-MEAS-DOE-070], [EQ-MEAS-DOE-071],
    [EQ-MEAS-DOE-073], [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141],
    [EQ-MEAS-DOE-142], [EQ-MEAS-DOE-143], [EQ-MEAS-DOE-144],
    [EQ-MEAS-DOE-145].

"""

from __future__ import annotations

import itertools
import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.design.blocking.partially_balanced_blocks import (
    IntrablockFit,
    analyze_ibd_intrablock,
    ibd_concurrence_matrix,
    ibd_information_matrix,
)

__all__ = [
    "AssociationScheme",
    "SchemeCheck",
    "SchemeEigenspace",
    "ThreeClassCheck",
    "ThreeClassDesign",
    "ThreeClassEfficiency",
    "ThreeClassParameters",
    "check_scheme_eigenstructure",
    "check_three_class",
    "cubic_product_design",
    "cubic_scheme",
    "product_blocks",
    "rectangular_product_design",
    "rectangular_scheme",
    "scheme_axioms",
]

# ======================================================================
# Association schemes with three classes
# ======================================================================


@dataclass(frozen=True, slots=True)
class SchemeEigenspace:
    """A nontrivial common eigenspace of the association matrices.

    Attributes:
        name: Short description of the eigenspace.
        multiplicity: Its dimension.
        eigenvalues: The eigenvalues of ``A_1, A_2, A_3`` on it.

    References:
        [EQ-MEAS-DOE-141].

    """

    name: str
    multiplicity: int
    eigenvalues: tuple[int, int, int]

    @_equation("EQ-MEAS-DOE-141")
    def __post_init__(self) -> None:
        """Store the eigenvalues as a tuple (so the scheme is hashable).

        References:
            [EQ-MEAS-DOE-141]. No mathematical equation is evaluated.

        """
        e = self.eigenvalues
        object.__setattr__(self, "eigenvalues", (e[0], e[1], e[2]))


@dataclass(frozen=True, slots=True)
class AssociationScheme:
    """A symmetric association scheme with three classes.

    Attributes:
        name: Short description.
        v: Number of treatments.
        classes: ``v x v`` matrix with entry ``0`` on the diagonal and the
            class ``1, 2`` or ``3`` of the pair elsewhere.
        class_names: One phrase for each class.
        valencies: Number of ``i``-th associates of a treatment, ``i = 1, 2,
            3``.
        eigenspaces: The three nontrivial common eigenspaces; the trivial
            one (all ones, eigenvalue ``n_i``) is implicit.

    Raises:
        ValueError: If the class matrix is not symmetric with a zero diagonal
            and classes in ``{1, 2, 3}`` off the diagonal, if a valency is not
            the number of treatments of that class in every row, or if the
            multiplicities or the traces of the eigenvalue table are
            inconsistent (``1 + sum m_e = v`` and ``n_i + sum m_e P_e(i) =
            0``), or if a valency or a multiplicity is below 1. The table is
            not otherwise checked here: a :class:`ThreeClassDesign` verifies
            it exactly, and :func:`check_scheme_eigenstructure` returns a
            residual.

    References:
        [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141].

    """

    name: str
    v: int
    classes: tuple[tuple[int, ...], ...]
    class_names: tuple[str, str, str]
    valencies: tuple[int, int, int]
    eigenspaces: tuple[SchemeEigenspace, SchemeEigenspace, SchemeEigenspace]

    @_equation("EQ-MEAS-DOE-140")
    @_equation("EQ-MEAS-DOE-141")
    def __post_init__(self) -> None:
        """Validate the class matrix and the necessary eigenvalue identities.

        Raises:
            ValueError: As listed for the class.

        References:
            [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141]. No mathematical equation is
            evaluated beyond the stated identities.

        """
        object.__setattr__(self, "classes", tuple(tuple(r) for r in self.classes))
        object.__setattr__(self, "class_names", tuple(self.class_names))
        object.__setattr__(self, "valencies", tuple(self.valencies))
        object.__setattr__(self, "eigenspaces", tuple(self.eigenspaces))
        v = self.v
        if len(self.classes) != v or any(len(row) != v for row in self.classes):
            raise ValueError("the class matrix must be v x v")
        for x in range(v):
            if self.classes[x][x] != 0:
                raise ValueError("the diagonal of the class matrix must be 0")
            for y in range(v):
                if self.classes[x][y] not in (0, 1, 2, 3) or (
                    x != y and self.classes[x][y] == 0
                ):
                    raise ValueError("classes off the diagonal must be 1, 2 or 3")
                if self.classes[x][y] != self.classes[y][x]:
                    raise ValueError("the class matrix must be symmetric")
        for i in (1, 2, 3):
            for x in range(v):
                if (
                    sum(1 for y in range(v) if self.classes[x][y] == i)
                    != (self.valencies[i - 1])
                ):
                    raise ValueError(f"treatment {x} does not have the valency")
        if any(n < 1 for n in self.valencies) or any(
            e.multiplicity < 1 for e in self.eigenspaces
        ):
            raise ValueError("valencies and multiplicities must be at least 1")
        if 1 + sum(e.multiplicity for e in self.eigenspaces) != v:
            raise ValueError("the multiplicities must add up to v - 1")
        for i in (1, 2, 3):
            trace = self.valencies[i - 1] + sum(
                e.multiplicity * e.eigenvalues[i - 1] for e in self.eigenspaces
            )
            if trace != 0:
                raise ValueError("the eigenvalues of an association matrix sum to 0")

    @_equation("EQ-MEAS-DOE-140")
    def association_matrices(self) -> tuple[tuple[tuple[int, ...], ...], ...]:
        """Return the matrices ``A_0 = I, A_1, A_2, A_3``.

        Returns:
            Four ``v x v`` 0-1 matrices; ``A_i[x][y] = 1`` when the pair
            belongs to class ``i``.

        References:
            [EQ-MEAS-DOE-140].

        """
        v = self.v
        return tuple(
            tuple(
                tuple(1 if self.classes[x][y] == i else 0 for y in range(v))
                for x in range(v)
            )
            for i in range(4)
        )


@_equation("EQ-MEAS-DOE-140")
@_equation("EQ-MEAS-DOE-141")
@_scientific_method(
    "uncertis.rectangular_scheme",
    operation="measurement.design.rectangular_association_scheme",
)
def rectangular_scheme(m: int, n: int) -> AssociationScheme:
    """Return the rectangular scheme of the ``m x n`` grid.

    Treatment ``i n + j`` is the cell ``(i, j)``. Two cells are first
    associates when they share the row, second associates when they share
    the column and third associates otherwise. The valencies are ``n - 1``,
    ``m - 1`` and ``(m - 1)(n - 1)``; the nontrivial eigenspaces are the
    contrasts between rows (multiplicity ``m - 1``), between columns
    (``n - 1``) and the interaction (``(m - 1)(n - 1)``), with eigenvalues
    ``(n - 1, -1, -(n - 1))``, ``(-1, m - 1, -(m - 1))`` and ``(-1, -1, 1)``
    [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141].

    Args:
        m: Number of rows, at least 2.
        n: Number of columns, at least 2.

    Returns:
        The scheme.

    Raises:
        ValueError: If ``m`` or ``n`` is not an integer of at least 2.

    References:
        [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141].

    """
    for value in (m, n):
        if isinstance(value, bool) or not isinstance(value, int) or value < 2:
            raise ValueError("m and n must be integers of at least 2")
    v = m * n
    classes = tuple(
        tuple(
            0 if (x == y) else 1 if x // n == y // n else 2 if x % n == y % n else 3
            for y in range(v)
        )
        for x in range(v)
    )
    return AssociationScheme(
        name=f"rectangular {m} x {n}",
        v=v,
        classes=classes,
        class_names=("same row", "same column", "neither"),
        valencies=(n - 1, m - 1, (m - 1) * (n - 1)),
        eigenspaces=(
            SchemeEigenspace("between rows", m - 1, (n - 1, -1, -(n - 1))),
            SchemeEigenspace("between columns", n - 1, (-1, m - 1, -(m - 1))),
            SchemeEigenspace("interaction", (m - 1) * (n - 1), (-1, -1, 1)),
        ),
    )


@_equation("EQ-MEAS-DOE-140")
@_equation("EQ-MEAS-DOE-141")
@_scientific_method(
    "uncertis.cubic_scheme", operation="measurement.design.association_scheme"
)
def cubic_scheme(s: int) -> AssociationScheme:
    """Return the cubic scheme of the ``s x s x s`` cube.

    Treatment ``(x s + y) s + z`` is the point ``(x, y, z)``; two points are
    ``i``-th associates when exactly ``i`` coordinates differ. The valencies
    are ``3 (s - 1)``, ``3 (s - 1)^2`` and ``(s - 1)^3``. The nontrivial
    eigenspaces are indexed by the number ``j`` of active coordinates, with
    multiplicity ``C(3, j) (s - 1)^j`` and eigenvalue of ``A_i`` equal to
    ``sum_t (-1)^t (s - 1)^(i - t) C(j, t) C(3 - j, i - t)``
    [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141].

    Args:
        s: Levels per coordinate, at least 2.

    Returns:
        The scheme with ``s^3`` treatments.

    Raises:
        ValueError: If ``s`` is not an integer of at least 2.

    References:
        [EQ-MEAS-DOE-140], [EQ-MEAS-DOE-141].

    """
    if isinstance(s, bool) or not isinstance(s, int) or s < 2:
        raise ValueError("s must be an integer of at least 2")
    v = s**3

    def coordinates(t: int) -> tuple[int, int, int]:
        """Return the cube coordinates of a treatment index.

        Args:
            t: Treatment index.

        Returns:
            The three coordinates.

        References:
            [EQ-MEAS-DOE-140]. No mathematical equation is evaluated.

        """
        return (t // (s * s), (t // s) % s, t % s)

    points = [coordinates(t) for t in range(v)]
    classes = tuple(
        tuple(sum(1 for a, b in zip(p, q, strict=True) if a != b) for q in points)
        for p in points
    )

    def krawtchouk(i: int, j: int) -> int:
        """Return the eigenvalue of ``A_i`` on the eigenspace of ``j`` coordinates.

        Args:
            i: Class, ``1 <= i <= 3``.
            j: Number of active coordinates, ``1 <= j <= 3``.

        Returns:
            The integer ``sum_t (-1)^t (s - 1)^(i - t) C(j, t) C(3 - j, i - t)``.

        References:
            [EQ-MEAS-DOE-141].

        """
        return sum(
            (-1) ** t * (s - 1) ** (i - t) * math.comb(j, t) * math.comb(3 - j, i - t)
            for t in range(0, i + 1)
            if i - t <= 3 - j
        )

    names = ("one coordinate", "two coordinates", "three coordinates")
    spaces = tuple(
        SchemeEigenspace(
            f"effect of {names[j - 1]}",
            math.comb(3, j) * (s - 1) ** j,
            (krawtchouk(1, j), krawtchouk(2, j), krawtchouk(3, j)),
        )
        for j in (1, 2, 3)
    )
    return AssociationScheme(
        name=f"cubic s={s}",
        v=v,
        classes=classes,
        class_names=(
            "one coordinate differs",
            "two coordinates differ",
            "three coordinates differ",
        ),
        valencies=(3 * (s - 1), 3 * (s - 1) ** 2, (s - 1) ** 3),
        eigenspaces=(spaces[0], spaces[1], spaces[2]),
    )


@dataclass(frozen=True, slots=True)
class SchemeCheck:
    """Result of the axiom check of an association scheme.

    Attributes:
        is_scheme: Whether the matrices commute and every product is an
            integer combination of the association matrices.
        intersection_numbers: ``p^k_ij`` as ``numbers[i - 1][j - 1][k - 1]``
            for the classes ``1 .. 3``; ``None`` when a product is not a
            combination.
        violations: One message per failed condition.

    References:
        [EQ-MEAS-DOE-140].

    """

    is_scheme: bool
    intersection_numbers: tuple[tuple[tuple[int, ...], ...], ...] | None
    violations: tuple[str, ...]


@_equation("EQ-MEAS-DOE-140")
@_scientific_method(
    "uncertis.scheme_axioms",
    operation="measurement.design.association_scheme_axiom_check",
)
def scheme_axioms(scheme: AssociationScheme) -> SchemeCheck:
    """Check the scheme axioms from the association matrices.

    For every pair of classes the product ``A_i A_j`` is formed with integer
    arithmetic. The scheme axioms hold when ``A_i A_j = A_j A_i`` and, for
    every class ``k``, the entries of the product over the pairs of class
    ``k`` take one value ``p^k_ij`` [EQ-MEAS-DOE-140]. The entry of a pair
    ``(x, y)`` counts the treatments ``z`` with ``(x, z)`` of class ``i`` and
    ``(z, y)`` of class ``j``.

    Args:
        scheme: The scheme.

    Returns:
        The check with the intersection numbers when the axioms hold.

    References:
        [EQ-MEAS-DOE-140].

    """
    v = scheme.v
    matrices = scheme.association_matrices()
    violations: list[str] = []
    numbers = [[[0] * 3 for _ in range(3)] for _ in range(3)]
    products = {}
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            a, b = matrices[i], matrices[j]
            cols = list(zip(*b, strict=True))
            products[(i, j)] = [
                [sum(p * q for p, q in zip(row, col, strict=True)) for col in cols]
                for row in a
            ]
    for i, j in ((1, 2), (1, 3), (2, 3)):
        if products[(i, j)] != products[(j, i)]:
            violations.append(f"A_{i} and A_{j} do not commute")
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            product = products[(i, j)]
            for k in (1, 2, 3):
                values = {
                    product[x][y]
                    for x in range(v)
                    for y in range(v)
                    if scheme.classes[x][y] == k
                }
                if len(values) != 1:
                    violations.append(
                        f"A_{i} A_{j} takes the values {sorted(values)} on the "
                        f"pairs of class {k}"
                    )
                else:
                    numbers[i - 1][j - 1][k - 1] = values.pop()
    if violations:
        return SchemeCheck(False, None, tuple(violations))
    frozen = tuple(tuple(tuple(row) for row in plane) for plane in numbers)
    return SchemeCheck(True, frozen, ())


@_equation("EQ-MEAS-DOE-141")
@_scientific_method(
    "uncertis.check_scheme_eigenstructure",
    operation="measurement.design.scheme_eigenstructure_check",
)
def check_scheme_eigenstructure(scheme: AssociationScheme) -> float:
    """Return the largest residual of the stored eigenvalue table.

    The idempotents ``E_0 = J / v`` and ``E_e = (1 / v) sum_i (m_e P_e(i) /
    n_i) A_i`` (with ``A_0 = I``, ``P_e(0) = n_0 = 1``, so the weight of
    ``A_0`` is ``m_e``) are formed from the stored table. If the table is
    right, ``E_e E_f = delta_ef E_e``,
    ``sum_e E_e = I`` and ``A_i = n_i E_0 + sum_e P_e(i) E_e``; the function
    returns the largest absolute deviation from these identities
    [EQ-MEAS-DOE-141].

    Args:
        scheme: The scheme.

    Returns:
        The largest absolute residual (zero up to rounding for a correct
        table).

    References:
        [EQ-MEAS-DOE-141].

    """
    v = scheme.v
    matrices = scheme.association_matrices()
    spaces = scheme.eigenspaces
    idempotents: list[list[list[float]]] = [[[1.0 / v] * v for _ in range(v)]]
    for space in spaces:
        weights = [float(space.multiplicity)] + [
            space.multiplicity * space.eigenvalues[i - 1] / scheme.valencies[i - 1]
            for i in (1, 2, 3)
        ]
        idempotents.append(
            [
                [
                    sum(weights[i] * matrices[i][x][y] for i in range(4)) / v
                    for y in range(v)
                ]
                for x in range(v)
            ]
        )
    worst = 0.0
    count = len(idempotents)
    for e in range(count):
        for f in range(e, count):
            cols = list(zip(*idempotents[f], strict=True))
            for x in range(v):
                row = idempotents[e][x]
                for y in range(v):
                    entry = math.fsum(p * q for p, q in zip(row, cols[y], strict=True))
                    target = idempotents[e][x][y] if e == f else 0.0
                    worst = max(worst, abs(entry - target))
    for x in range(v):
        for y in range(v):
            total = math.fsum(idempotents[e][x][y] for e in range(count))
            worst = max(worst, abs(total - matrices[0][x][y]))
            for i in (1, 2, 3):
                value = scheme.valencies[i - 1] * idempotents[0][x][y] + math.fsum(
                    spaces[e - 1].eigenvalues[i - 1] * idempotents[e][x][y]
                    for e in (1, 2, 3)
                )
                worst = max(worst, abs(value - matrices[i][x][y]))
    return worst


# ======================================================================
# Partial balance on a scheme
# ======================================================================


@dataclass(frozen=True, slots=True)
class ThreeClassParameters:
    """Parameters of a block design that is partially balanced on a scheme.

    Attributes:
        v: Number of treatments.
        b: Number of blocks.
        r: Replication of every treatment.
        k: Block size.
        lambdas: Concurrences ``lambda_1, lambda_2, lambda_3`` of two
            treatments of class 1, 2 and 3.

    References:
        [EQ-MEAS-DOE-142].

    """

    v: int
    b: int
    r: int
    k: int
    lambdas: tuple[int, int, int]


@dataclass(frozen=True, slots=True)
class ThreeClassCheck:
    """Result of the counting check of partial balance on a scheme.

    Attributes:
        is_partially_balanced: Whether every condition holds.
        parameters: The parameters, or ``None`` when a condition fails.
        violations: One message per failed condition.
        offending_pair: The first pair (in lexicographic order) of the first
            class (by its first deviating pair) whose concurrence differs
            from the most common concurrence of its class, or ``None``.
        reference_pair: The first pair of that class with the most common
            concurrence, or ``None``.

    References:
        [EQ-MEAS-DOE-142].

    """

    is_partially_balanced: bool
    parameters: ThreeClassParameters | None
    violations: tuple[str, ...]
    offending_pair: tuple[int, int] | None
    reference_pair: tuple[int, int] | None


@_equation("EQ-MEAS-DOE-142")
@_scientific_method(
    "uncertis.check_three_class",
    operation="measurement.design.three_class_partial_balance_check",
)
def check_three_class(
    blocks: Sequence[Sequence[int]], scheme: AssociationScheme
) -> ThreeClassCheck:
    """Check by counting that blocks are partially balanced on a scheme.

    The treatments are ``0 .. v - 1`` with ``v = scheme.v``. The design is
    partially balanced when every block has the same size ``k`` without
    repeated treatments, every treatment is replicated ``r`` times and the
    pairs of each class concur in one number ``lambda_i`` of blocks
    [EQ-MEAS-DOE-142]. For each class the reference value is the most common
    concurrence among its pairs (ties go to the smallest value); the first
    pair of the class that concurs differently is reported with the first
    pair that has the reference value. When the design was obtained by
    changing a few blocks of a partially balanced one and the class keeps a
    majority of unchanged pairs, the reported pair of that class is a changed
    pair; with no majority the rule cannot tell which side was changed. The
    ``offending_pair`` of the result is the smallest deviating pair over all
    classes, so it can come from a class without a majority while another
    class has one; the message of each class is listed in ``violations``.

    Args:
        blocks: Treatments of each block.
        scheme: The association scheme.

    Returns:
        The check with the parameters when every condition holds.

    References:
        [EQ-MEAS-DOE-142].

    """
    v = scheme.v
    rows = [tuple(block) for block in blocks]
    if not rows:
        return ThreeClassCheck(False, None, ("need at least one block",), None, None)
    structure: list[str] = []
    if any(
        isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < v
        for block in rows
        for t in block
    ):
        structure.append(f"treatments must be integers 0 .. {v - 1}")
        return ThreeClassCheck(False, None, tuple(structure), None, None)
    if any(len(set(block)) != len(block) for block in rows):
        structure.append("a treatment appears twice in one block")
    k = len(rows[0])
    if k < 2 or any(len(block) != k for block in rows):
        structure.append("blocks must have one size of at least 2")
    if structure:
        return ThreeClassCheck(False, None, tuple(structure), None, None)
    counts = [[0] * v for _ in range(v)]
    for block in rows:
        for a in block:
            for c in block:
                counts[a][c] += 1
    violations: list[str] = []
    reps = {counts[i][i] for i in range(v)}
    if len(reps) != 1:
        violations.append(f"replications differ: {sorted(reps)}")
    by_class: dict[int, list[tuple[int, int]]] = {1: [], 2: [], 3: []}
    for pair in itertools.combinations(range(v), 2):
        by_class[scheme.classes[pair[0]][pair[1]]].append(pair)
    lam: list[int] = []
    offending: tuple[int, int] | None = None
    reference: tuple[int, int] | None = None
    for cls in (1, 2, 3):
        pairs = by_class[cls]
        tally = Counter(counts[a][c] for a, c in pairs)
        top = max(tally.values())
        mode = min(value for value, n in tally.items() if n == top)
        lam.append(mode)
        if len(tally) > 1:
            ref = next(p for p in pairs if counts[p[0]][p[1]] == mode)
            bad = next(p for p in pairs if counts[p[0]][p[1]] != mode)
            n_bad = sum(n for value, n in tally.items() if value != mode)
            violations.append(
                f"treatments {bad[0]} and {bad[1]} "
                f"({scheme.class_names[cls - 1]}) concur in "
                f"{counts[bad[0]][bad[1]]} blocks, but the most common "
                f"concurrence of the class is {mode} (treatments {ref[0]} and "
                f"{ref[1]}); {n_bad} of {len(pairs)} pairs of the class differ"
            )
            if offending is None or bad < offending:
                offending, reference = bad, ref
    if violations:
        return ThreeClassCheck(False, None, tuple(violations), offending, reference)
    params = ThreeClassParameters(v, len(rows), reps.pop(), k, (lam[0], lam[1], lam[2]))
    return ThreeClassCheck(True, params, (), None, None)


@dataclass(frozen=True, slots=True)
class ThreeClassEfficiency:
    """The three efficiency factors of a design on a three-class scheme.

    Each factor is an eigenvalue of the information matrix divided by the
    replication ``r``.

    Attributes:
        names: Names of the eigenspaces of the scheme.
        factors: The factors, one per eigenspace.
        multiplicities: The dimensions of the eigenspaces.
        average: Harmonic mean of the factors over all ``v - 1`` contrasts;
            zero when a factor is zero.
        connected: Whether every factor is positive (decided exactly).

    References:
        [EQ-MEAS-DOE-143].

    """

    names: tuple[str, str, str]
    factors: tuple[float, float, float]
    multiplicities: tuple[int, int, int]
    average: float
    connected: bool


@cache
@_equation("EQ-MEAS-DOE-141")
def _verify_table(scheme: AssociationScheme) -> None:
    """Refuse a scheme whose stored eigenvalue table is wrong.

    In exact integer arithmetic: the axioms must hold (``scheme_axioms``),
    each eigenspace must give a character of the algebra, ``P_e(i) P_e(j) =
    sum_k p^k_ij P_e(k) + delta_ij n_i``, the three tuples must differ from
    each other and from the valencies, and the traces were checked at
    construction. The Bose-Mesner algebra (commutative and semisimple, being
    closed under transpose) of dimension 4 has exactly four characters
    (classical, not read), so distinct characters with the trace identities
    fix the table, including the multiplicities [EQ-MEAS-DOE-141]. Only
    integer tables can be represented, because the checks are exact integer
    arithmetic.

    Args:
        scheme: The scheme.

    Raises:
        ValueError: If a condition fails.

    References:
        [EQ-MEAS-DOE-141].

    """
    axioms = scheme_axioms(scheme)
    if not axioms.is_scheme or axioms.intersection_numbers is None:
        raise ValueError("the class matrix is not an association scheme")
    p = axioms.intersection_numbers
    tuples = [space.eigenvalues for space in scheme.eigenspaces]
    if len({*tuples, scheme.valencies}) != 4:
        raise ValueError("the eigenvalue table repeats a character")
    for chi in tuples:
        for i in (1, 2, 3):
            for j in (1, 2, 3):
                rhs = sum(p[i - 1][j - 1][k - 1] * chi[k - 1] for k in (1, 2, 3))
                if i == j:
                    rhs += scheme.valencies[i - 1]
                if chi[i - 1] * chi[j - 1] != rhs:
                    raise ValueError(
                        "the eigenvalue table of the scheme is wrong: an "
                        "eigenspace does not give a character of the algebra"
                    )


@dataclass(frozen=True, slots=True)
class ThreeClassDesign:
    """A block design that is partially balanced on a three-class scheme.

    Args:
        scheme: The association scheme.
        blocks: Blocks as sorted tuples of treatment indices.
        name: Short description of the construction.

    Raises:
        ValueError: If the counting check of :func:`check_three_class` fails
            (the message names a pair that deviates from the most common
            concurrence of its class), if the class matrix is not an
            association scheme, or if the stored eigenvalue table is wrong
            (an eigenspace is not a character of the algebra, or the tuples
            repeat).

    References:
        [EQ-MEAS-DOE-142].

    """

    scheme: AssociationScheme
    blocks: tuple[tuple[int, ...], ...]
    name: str = ""

    @_equation("EQ-MEAS-DOE-142")
    def __post_init__(self) -> None:
        """Validate and normalise the design.

        Raises:
            ValueError: If a condition of :func:`check_three_class` fails or
                the eigenvalue table of the scheme is not a set of characters
                of its algebra (see :func:`_verify_table`).

        References:
            [EQ-MEAS-DOE-142]. No mathematical equation is evaluated.

        """
        _verify_table(self.scheme)
        blocks = tuple(tuple(sorted(b)) for b in self.blocks)
        found = check_three_class(blocks, self.scheme)
        if not found.is_partially_balanced:
            raise ValueError(
                "not partially balanced on the scheme: " + "; ".join(found.violations)
            )
        object.__setattr__(self, "blocks", blocks)

    @property
    @_equation("EQ-MEAS-DOE-142")
    def parameters(self) -> ThreeClassParameters:
        """Return ``(v, b, r, k, (lambda_1, lambda_2, lambda_3))``.

        Returns:
            The parameters found by counting.

        References:
            [EQ-MEAS-DOE-142]. No mathematical equation is evaluated.

        """
        found = check_three_class(self.blocks, self.scheme).parameters
        if found is None:  # pragma: no cover - validated at construction
            raise ValueError("design is not partially balanced")
        return found

    @property
    @_equation("EQ-MEAS-DOE-142")
    def concurrence_matrix(self) -> tuple[tuple[int, ...], ...]:
        """Return the concurrence matrix ``N N'``.

        Returns:
            The ``v x v`` matrix of concurrences.

        References:
            [EQ-MEAS-DOE-142].

        """
        return ibd_concurrence_matrix(self.blocks, range(self.scheme.v))

    @property
    @_equation("EQ-MEAS-DOE-143")
    def information_matrix(self) -> tuple[tuple[float, ...], ...]:
        """Return the information matrix ``C = r I - N N' / k``.

        Returns:
            The ``v x v`` matrix.

        References:
            [EQ-MEAS-DOE-143].

        """
        return ibd_information_matrix(self.blocks, range(self.scheme.v))

    @_equation("EQ-MEAS-DOE-143")
    def _eigenvalues(self) -> tuple[Fraction, Fraction, Fraction]:
        """Return the exact eigenvalues of the information matrix.

        The eigenvalue on the eigenspace ``e`` is ``r - (r + sum_i lambda_i
        P_e(i)) / k`` [EQ-MEAS-DOE-143].

        Returns:
            The three eigenvalues as fractions.

        References:
            [EQ-MEAS-DOE-143].

        """
        p = self.parameters
        values = tuple(
            p.r
            - Fraction(
                p.r
                + sum(
                    lam * e for lam, e in zip(p.lambdas, space.eigenvalues, strict=True)
                ),
                p.k,
            )
            for space in self.scheme.eigenspaces
        )
        return (values[0], values[1], values[2])

    @property
    @_equation("EQ-MEAS-DOE-143")
    def eigenvalues(self) -> tuple[float, float, float]:
        """Return the three nonzero-multiplicity eigenvalues of ``C``.

        Returns:
            The eigenvalues in the order of ``scheme.eigenspaces``; ``C``
            has the further eigenvalue 0 on the all-ones vector.

        References:
            [EQ-MEAS-DOE-143].

        """
        a, b, c = self._eigenvalues()
        return (float(a), float(b), float(c))

    @property
    @_equation("EQ-MEAS-DOE-143")
    def efficiency(self) -> ThreeClassEfficiency:
        """Return the three efficiency factors and their harmonic mean.

        Returns:
            The factors (eigenvalue over ``r``), multiplicities and the
            harmonic mean over the ``v - 1`` contrasts.

        References:
            [EQ-MEAS-DOE-143].

        """
        p = self.parameters
        theta = self._eigenvalues()
        spaces = self.scheme.eigenspaces
        factors = tuple(float(t / p.r) for t in theta)
        connected = all(t > 0 for t in theta)
        if connected:
            denominator = sum(
                Fraction(e.multiplicity) * p.r / t
                for e, t in zip(spaces, theta, strict=True)
            )
            average = float((p.v - 1) / denominator)
        else:
            average = 0.0
        return ThreeClassEfficiency(
            names=(spaces[0].name, spaces[1].name, spaces[2].name),
            factors=(factors[0], factors[1], factors[2]),
            multiplicities=(
                spaces[0].multiplicity,
                spaces[1].multiplicity,
                spaces[2].multiplicity,
            ),
            average=average,
            connected=connected,
        )

    @_equation("EQ-MEAS-DOE-144")
    def _contrast_variances(
        self,
    ) -> tuple[Fraction | None, Fraction | None, Fraction | None]:
        """Return the exact variance factors of elementary contrasts.

        For a pair of class ``c`` the squared length of the projection of
        ``e_x - e_y`` on the eigenspace ``e`` is ``(2 m_e / v)(1 - P_e(c) /
        n_c)``; the variance factor is the sum of these over ``theta_e``
        [EQ-MEAS-DOE-144]. ``None`` stands for an infinite variance (a
        loaded eigenspace with ``theta_e = 0``).

        Returns:
            One fraction or ``None`` for each class.

        References:
            [EQ-MEAS-DOE-144].

        """
        theta = self._eigenvalues()
        scheme = self.scheme
        out: list[Fraction | None] = []
        for c in (1, 2, 3):
            total = Fraction(0)
            infinite = False
            for space, t in zip(scheme.eigenspaces, theta, strict=True):
                weight = Fraction(2 * space.multiplicity, scheme.v) * (
                    1 - Fraction(space.eigenvalues[c - 1], scheme.valencies[c - 1])
                )
                if weight == 0:
                    continue
                if t == 0:
                    infinite = True
                    break
                total += weight / t
            out.append(None if infinite else total)
        return (out[0], out[1], out[2])

    @property
    @_equation("EQ-MEAS-DOE-144")
    def variance_factors(self) -> tuple[float, float, float]:
        """Return ``Var(tau_x - tau_y) / sigma^2`` for a pair of each class.

        Returns:
            One value for each class 1, 2, 3; ``inf`` when the contrast has
            no information.

        References:
            [EQ-MEAS-DOE-144].

        """
        values = tuple(
            math.inf if q is None else float(q) for q in self._contrast_variances()
        )
        return (values[0], values[1], values[2])

    @_equation("EQ-MEAS-DOE-144")
    def variance_factor(self, first: int, second: int) -> float:
        """Return the variance factor of the contrast of two treatments.

        Args:
            first: Treatment index.
            second: Treatment index, different from ``first``.

        Returns:
            The entry of :attr:`variance_factors` for the class of the pair.

        Raises:
            ValueError: If an index is out of range or the two are equal.

        References:
            [EQ-MEAS-DOE-144].

        """
        v = self.scheme.v
        if (
            any(isinstance(t, bool) or not isinstance(t, int) for t in (first, second))
            or not (0 <= first < v and 0 <= second < v)
            or first == second
        ):
            raise ValueError("need two different integer treatments in 0 .. v - 1")
        return self.variance_factors[self.scheme.classes[first][second] - 1]

    @_equation("EQ-MEAS-DOE-073")
    def analyze_intrablock(self, response: Sequence[Sequence[float]]) -> IntrablockFit:
        """Analyse a response by the intra-block method of the existing module.

        Args:
            response: Responses aligned with :attr:`blocks`.

        Returns:
            The result of :func:`uncertis.measurement.design.analyze_ibd_intrablock`
            with the treatments ``0 .. v - 1``.

        References:
            [EQ-MEAS-DOE-073].

        """
        return analyze_ibd_intrablock(
            self.blocks, response, tuple(range(self.scheme.v))
        )


# ======================================================================
# Product constructions
# ======================================================================


@_equation("EQ-MEAS-DOE-145")
@_scientific_method(
    "uncertis.product_blocks", operation="measurement.design.product_block_construction"
)
def product_blocks(
    factors: Sequence[tuple[Sequence[Sequence[int]], int]],
) -> tuple[tuple[int, ...], ...]:
    """Return the blocks of the product of block designs.

    Each factor is a list of blocks on the treatments ``0 .. v_c - 1``. Every
    choice of one block from each factor gives a block of the product, the
    set of all cells whose coordinate ``c`` lies in the chosen block of
    factor ``c``; the cell ``(t_1, ..., t_d)`` is numbered in mixed radix,
    ``((t_1 v_2 + t_2) v_3 + t_3) ...`` [EQ-MEAS-DOE-145].

    Args:
        factors: Pairs ``(blocks, v)`` of block lists and treatment counts.

    Returns:
        The blocks as sorted tuples, the first factor varying slowest.

    Raises:
        ValueError: If there is no factor, a ``v`` is not an integer of at
            least 1, a treatment is not an integer, a block is empty,
            repeats a treatment or leaves ``0 .. v - 1``.

    References:
        [EQ-MEAS-DOE-145].

    """
    if not factors:
        raise ValueError("need at least one factor")
    radices = [v for _, v in factors]
    if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in radices):
        raise ValueError(
            "the number of treatments of a factor must be an integer of at least 1"
        )
    cleaned: list[list[tuple[int, ...]]] = []
    for (blocks, _), v in zip(factors, radices, strict=True):
        rows = [tuple(block) for block in blocks]
        if not rows or any(
            len(block) == 0
            or len(set(block)) != len(block)
            or any(
                isinstance(t, bool) or not isinstance(t, int) or not 0 <= t < v
                for t in block
            )
            for block in rows
        ):
            raise ValueError(
                "blocks of a factor must be nonempty sets of treatments in 0 .. v - 1"
            )
        cleaned.append(rows)
    out: list[tuple[int, ...]] = []
    for choice in itertools.product(*cleaned):
        cells = []
        for coords in itertools.product(*choice):
            index = 0
            for t, v in zip(coords, radices, strict=True):
                index = index * v + t
            cells.append(index)
        out.append(tuple(sorted(cells)))
    return tuple(out)


@_equation("EQ-MEAS-DOE-145")
def rectangular_product_design(
    blocks_rows: Sequence[Sequence[int]],
    v_rows: int,
    blocks_columns: Sequence[Sequence[int]],
    v_columns: int,
) -> ThreeClassDesign:
    """Build a rectangular design from a design on the rows and one on the columns.

    The blocks are the products of a block of the first design and a block
    of the second [EQ-MEAS-DOE-145]. If the first design has replication
    ``r_1`` and every pair of its treatments concurs ``mu_1`` times, and the
    second has ``r_2`` and ``mu_2``, the product has ``r = r_1 r_2``,
    ``lambda_1 = r_1 mu_2`` (same row), ``lambda_2 = mu_1 r_2`` (same
    column) and ``lambda_3 = mu_1 mu_2``; a single block holding all
    treatments has ``r = mu``. The counting check decides the result, so a
    factor that is not balanced is refused.

    Args:
        blocks_rows: Blocks on the ``m = v_rows`` row treatments.
        v_rows: Number of rows, at least 2.
        blocks_columns: Blocks on the ``n = v_columns`` column treatments.
        v_columns: Number of columns, at least 2.

    Returns:
        The verified design with ``m n`` treatments.

    Raises:
        ValueError: If the factors are invalid or the product is not
            partially balanced on the rectangular scheme.

    References:
        [EQ-MEAS-DOE-145].

    """
    scheme = rectangular_scheme(v_rows, v_columns)
    blocks = product_blocks([(blocks_rows, v_rows), (blocks_columns, v_columns)])
    return ThreeClassDesign(
        scheme, blocks, f"rectangular product {v_rows} x {v_columns}"
    )


@_equation("EQ-MEAS-DOE-145")
def cubic_product_design(blocks: Sequence[Sequence[int]], s: int) -> ThreeClassDesign:
    """Build a cubic design from one design used on all three coordinates.

    The blocks are the products ``B x B' x B''`` of three blocks of the
    given design on ``s`` treatments [EQ-MEAS-DOE-145]. If the design has
    replication ``r`` and concurrence ``mu`` for every pair, two points
    differing in ``d`` coordinates concur in ``r^(3 - d) mu^d`` blocks. The
    counting check decides the result, so an unbalanced design is refused.

    Args:
        blocks: Blocks on the treatments ``0 .. s - 1``.
        s: Number of treatments of the factor design, at least 2.

    Returns:
        The verified design with ``s^3`` treatments.

    Raises:
        ValueError: If the factor is invalid or the product is not partially
            balanced on the cubic scheme.

    References:
        [EQ-MEAS-DOE-145].

    """
    scheme = cubic_scheme(s)
    product = product_blocks([(blocks, s), (blocks, s), (blocks, s)])
    return ThreeClassDesign(scheme, product, f"cubic product s={s}")
