"""Proofs that a polynomial is not negative.

If ``p = s_0 + s_1 g_1 + ... + q_1 h_1 + ...`` with sums of squares ``s_i`` then
``p >= 0`` wherever all ``g_i >= 0`` and ``h_j = 0`` ([EQ-OPT-SOS-001]). A sum of
squares is ``v'Q v`` with the monomials ``v`` and a positive semidefinite matrix
``Q``, so such a representation is found by a semidefinite program. The numbers of
that program are only approximate. Here they are turned into a proof: the matrices
are rounded to rational numbers, the identity is restored exactly, and the
definiteness is checked by elimination in rational arithmetic
([EQ-OPT-SOS-002]). What remains is a finite computation with whole numbers that
anybody can repeat.

Main entry points:
    ``certify_nonnegative``: search for a proof.
    ``NonnegativityCertificate``: the proof with ``verify``.

Assumptions:
    The coefficients are the exact binary or rational values that are given.

Common pitfalls:
    - No certificate of a given order is no statement about the polynomial. A
      higher order may succeed.
    - A polynomial that vanishes somewhere has no room for rounding. Ask for a
      bound slightly below zero. A zero at the origin is no obstacle when the
      missing monomials show it.

References:
    [EQ-OPT-SOS-001], [EQ-OPT-SOS-002], [REF-PARRILO-2003], [REF-PUTINAR-1993],
    [REF-PEYRL-PARRILO-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg._rational import solve_exact
from uncertis.numerics.optimize.convex.cones import Cone
from uncertis.numerics.optimize.convex.conic import ConicResult, solve_conic
from uncertis.numerics.optimize.polynomial.algebra import Polynomial, monomials
from uncertis.numerics.optimize.polynomial.scaling import PolynomialUnits

__all__ = ["CertificateError", "NonnegativityCertificate", "certify_nonnegative"]

Index = tuple[int, ...]
Gram = tuple[tuple[Fraction, ...], ...]
Given = Polynomial | Callable[[Sequence[Any]], Any]


class CertificateError(ArithmeticError):
    """No certificate of the requested form was found.

    References:
        [EQ-OPT-SOS-001].

    """


@_equation("EQ-OPT-SOS-002")
def semidefinite_exactly(matrix: Sequence[Sequence[Fraction]]) -> bool:
    """Return whether a rational symmetric matrix is positive semidefinite.

    References:
        [EQ-OPT-SOS-002]. The pivots of an exact elimination are not negative,
        and a zero pivot has a zero row.

    """
    rows = [list(row) for row in matrix]
    n = len(rows)
    if any(rows[i][j] != rows[j][i] for i in range(n) for j in range(i)):
        return False
    for k in range(n):
        pivot = rows[k][k]
        if pivot < 0:
            return False
        if pivot == 0:
            if any(rows[k][k + 1 :]):
                return False
            continue
        for i in range(k + 1, n):
            factor = rows[i][k] / pivot
            if factor:
                rows[i] = [
                    a - factor * b for a, b in zip(rows[i], rows[k], strict=True)
                ]
    return True


@dataclass(frozen=True, slots=True)
class NonnegativityCertificate:
    """A proof of ``p - bound >= 0`` on a set given by polynomials.

    Attributes:
        polynomial: ``p``.
        bound: The proved lower bound.
        inequalities: The ``g_i`` of the set ``g_i >= 0``.
        equalities: The ``h_j`` of ``h_j = 0``.
        bases: Monomials of ``s_0`` and of every ``s_i``.
        grams: The rational matrices ``Q_i``.
        factors: The polynomials ``q_j``.

    References:
        [EQ-OPT-SOS-001], [EQ-OPT-SOS-002], [REF-PEYRL-PARRILO-2008].

    """

    polynomial: Polynomial
    bound: Fraction
    inequalities: tuple[Polynomial, ...]
    equalities: tuple[Polynomial, ...]
    bases: tuple[tuple[Index, ...], ...] = field(repr=False)
    grams: tuple[Gram, ...] = field(repr=False)
    factors: tuple[Polynomial, ...] = field(repr=False)

    @_equation("EQ-OPT-SOS-001")
    def square_sum(self, block: int) -> Polynomial:
        """Return the sum of squares ``s_i`` as a polynomial.

        References:
            [EQ-OPT-SOS-001]. ``v'Q v`` is expanded.

        """
        table: dict[Index, Fraction] = {}
        basis, gram = self.bases[block], self.grams[block]
        for a, row in zip(basis, gram, strict=True):
            for b, value in zip(basis, row, strict=True):
                key = tuple(p + q for p, q in zip(a, b, strict=True))
                table[key] = table.get(key, Fraction(0)) + value
        return Polynomial(self.polynomial.dimension, table)

    @_equation("EQ-OPT-SOS-001")
    @_equation("EQ-OPT-SOS-002")
    def verify(self) -> bool:
        """Check the proof in rational arithmetic from its data alone.

        Returns:
            Whether the identity holds exactly and all matrices are positive
            semidefinite.

        References:
            [EQ-OPT-SOS-001], [EQ-OPT-SOS-002]. Nothing of the search is used.

        """
        total = self.square_sum(0)
        for k, g in enumerate(self.inequalities):
            total = total + self.square_sum(k + 1) * g
        for q, h in zip(self.factors, self.equalities, strict=True):
            total = total + q * h
        return self.polynomial - self.bound == total and all(
            map(semidefinite_exactly, self.grams)
        )


@_equation("EQ-OPT-SOS-001")
def substituted(
    certificate: NonnegativityCertificate,
    inner: Sequence[Polynomial],
    polynomial: Polynomial,
    inequalities: Sequence[Polynomial],
    equalities: Sequence[Polynomial],
) -> NonnegativityCertificate:
    """Return a certificate after an affine change of the variables.

    Args:
        certificate: A certificate in the variables ``w`` whose bases hold all
            monomials up to some degree.
        inner: The old variables ``w`` as affine functions of the new ones.
        polynomial: The polynomial in the new variables.
        inequalities: The inequalities in the new variables.
        equalities: The equalities in the new variables.

    References:
        [EQ-OPT-SOS-001]. With ``v(w) = T v(x)`` the matrix becomes ``T'Q T``.

    """
    n = polynomial.dimension
    grams, bases = [], []
    for basis, gram in zip(certificate.bases, certificate.grams, strict=True):
        rows = [Polynomial(n, {a: 1}).composed(inner).coefficients for a in basis]
        fresh = sorted({k for row in rows for k in row}, key=lambda k: (sum(k), k))
        table = [[row.get(k, Fraction(0)) for k in fresh] for row in rows]
        half = [
            [
                sum((q * t[j] for q, t in zip(line, table, strict=True)), Fraction(0))
                for j in range(len(fresh))
            ]
            for line in gram
        ]
        grams.append(
            tuple(
                tuple(
                    sum(
                        (t[i] * h[j] for t, h in zip(table, half, strict=True)),
                        Fraction(0),
                    )
                    for j in range(len(fresh))
                )
                for i in range(len(fresh))
            )
        )
        bases.append(tuple(fresh))
    return NonnegativityCertificate(
        polynomial=polynomial,
        bound=certificate.bound,
        inequalities=tuple(inequalities),
        equalities=tuple(equalities),
        bases=tuple(bases),
        grams=tuple(grams),
        factors=tuple(q.composed(inner) for q in certificate.factors),
    )


class MomentProblem:
    """The semidefinite program over the moments of a measure on a set.

    Its multipliers are the matrices of the sums of squares.

    References:
        [EQ-OPT-SOS-001], [EQ-OPT-MOM-001].

    """

    @_equation("EQ-OPT-SOS-001")
    @_equation("EQ-OPT-MOM-001")
    @_source("REF-PUTINAR-1993", where=None, relation="background")
    def __init__(
        self,
        dimension: int,
        inequalities: Sequence[Polynomial],
        equalities: Sequence[Polynomial],
        order: int,
        target: Polynomial | None = None,
    ) -> None:
        """Lay out the moment matrices.

        Args:
            dimension: Number of variables.
            inequalities: The ``g_i``.
            equalities: The ``h_j``.
            order: Half of the largest degree of a moment.
            target: The polynomial whose representation is wanted; monomials
                that cannot occur in the squares are then left out.

        References:
            [EQ-OPT-SOS-001], [EQ-OPT-MOM-001], [REF-PUTINAR-1993].

        """
        self.dimension = dimension
        self.order = order
        one = Polynomial.constant(dimension, 1)
        self.weights = [one, *inequalities]
        self.equalities = list(equalities)
        self.bases: list[list[Index]] = []
        for g in self.weights:
            half = order - (g.degree + 1) // 2
            if half < 0:
                raise ValueError("the order is too low for a constraint")
            self.bases.append(monomials(dimension, half))
        if target is not None:
            free = {
                tuple(p + q for p, q in zip(index, shift, strict=True))
                for h in self.equalities
                for shift in monomials(dimension, 2 * order - h.degree)
                for index in h.coefficients
            }
            self.bases = _needed(
                self.bases, self.weights, free | set(target.coefficients)
            )
        self.places: dict[Index, int] = {}
        self.blocks: list[list[dict[Index, Fraction]]] = []
        for g, basis in zip(self.weights, self.bases, strict=True):
            entries = []
            for j, b in enumerate(basis):
                for a in basis[j:]:
                    entry: dict[Index, Fraction] = {}
                    for index, value in g.coefficients.items():
                        key = tuple(
                            p + q + r for p, q, r in zip(a, b, index, strict=True)
                        )
                        entry[key] = entry.get(key, Fraction(0)) + value
                        self.places.setdefault(key, len(self.places))
                    entries.append(entry)
            self.blocks.append(entries)
        self.multiples: list[tuple[int, Index, dict[Index, Fraction]]] = []
        for k, h in enumerate(self.equalities):
            for shift in monomials(dimension, 2 * order - h.degree):
                line: dict[Index, Fraction] = {}
                for index, value in h.coefficients.items():
                    key = tuple(p + q for p, q in zip(index, shift, strict=True))
                    line[key] = value
                    self.places.setdefault(key, len(self.places))
                self.multiples.append((k, shift, line))

    @_equation("EQ-OPT-SOS-001")
    def rows(self) -> tuple[list[list[float]], list[Cone]]:
        """Return ``-M(y)`` as rows in the moments and the cones.

        References:
            [EQ-OPT-SOS-001]. The moment matrices are positive semidefinite.

        """
        size = len(self.places)
        root = math.sqrt(2.0)
        table = []
        cones = []
        for basis, entries in zip(self.bases, self.blocks, strict=True):
            n = len(basis)
            at = 0
            for j in range(n):
                for i in range(j, n):
                    row = [0.0] * size
                    factor = -1.0 if i == j else -root
                    for key, value in entries[at].items():
                        row[self.places[key]] += factor * float(value)
                    table.append(row)
                    at += 1
            if n:
                cones.append(Cone("semidefinite", n))
        return table, cones

    @_equation("EQ-OPT-SOS-001")
    def vector(self, polynomial: Polynomial) -> list[float]:
        """Return the coefficients of a polynomial in the order of the moments.

        Raises:
            CertificateError: If a monomial cannot be represented.

        References:
            [EQ-OPT-SOS-001]. The linear functional of the moments.

        """
        out = [0.0] * len(self.places)
        for index, value in polynomial.coefficients.items():
            if index not in self.places:
                raise CertificateError(
                    "a monomial of the polynomial cannot be represented by squares "
                    "of this order"
                )
            out[self.places[index]] = float(value)
        return out


@_equation("EQ-OPT-SOS-001")
def _needed(
    bases: Sequence[list[Index]], weights: Sequence[Polynomial], given: set[Index]
) -> list[list[Index]]:
    """Drop monomials whose squares can neither occur nor cancel.

    If a monomial that the polynomial does not have can come only from squares
    with factors of one sign, these squares are zero, and with them their rows.
    Without this step the matrices of such a problem are never regular.

    References:
        [EQ-OPT-SOS-001]. The rule is repeated until nothing changes.

    """
    kept = [list(basis) for basis in bases]
    while True:
        sources: dict[Index, set[tuple[int, Index]]] = {}
        blocked = set(given)
        signs: dict[Index, int] = {}
        for block, (basis, g) in enumerate(zip(kept, weights, strict=True)):
            for i, a in enumerate(basis):
                for b in basis[: i + 1]:
                    for index, value in g.coefficients.items():
                        key = tuple(
                            p + q + r for p, q, r in zip(a, b, index, strict=True)
                        )
                        sign = 1 if value > 0 else -1
                        if a != b or signs.setdefault(key, sign) != sign:
                            blocked.add(key)
                        else:
                            sources.setdefault(key, set()).add((block, a))
        lost = {
            item
            for key, items in sources.items()
            if key not in blocked
            for item in items
        }
        if not lost:
            return kept
        kept = [
            [a for a in basis if (block, a) not in lost]
            for block, basis in enumerate(kept)
        ]


@_equation("EQ-OPT-SOS-001")
def as_polynomial(value: Given, dimension: int) -> Polynomial:
    """Return a polynomial from a polynomial or a function.

    Raises:
        ValueError: If the number of variables is wrong.

    References:
        [EQ-OPT-SOS-001]. No equation is evaluated.

    """
    if isinstance(value, Polynomial):
        if value.dimension != dimension:
            raise ValueError("a polynomial has the wrong number of variables")
        return value
    return Polynomial.from_function(value, dimension)


@_equation("EQ-OPT-SOS-001")
@_equation("EQ-OPT-SOS-002")
@_source("REF-PARRILO-2003", where=None, relation="background")
@_source("REF-PUTINAR-1993", where=None, relation="background")
@_source("REF-PEYRL-PARRILO-2008", where=None, relation="background")
def certify_nonnegative(
    polynomial: Given,
    dimension: int,
    *,
    inequalities: Sequence[Given] = (),
    equalities: Sequence[Given] = (),
    bound: Fraction | float = 0,
    order: int | None = None,
) -> NonnegativityCertificate:
    """Return a proof of ``p >= bound`` on the set ``g_i >= 0``, ``h_j = 0``.

    Args:
        polynomial: ``p``, a polynomial or a function that computes one.
        dimension: Number of variables.
        inequalities: The ``g_i``; none for the whole space.
        equalities: The ``h_j``.
        bound: The bound to prove.
        order: Half of the largest degree in the representation; the smallest
            possible one by default.

    Returns:
        The certificate; ``verify`` has been run on it.

    Raises:
        CertificateError: If no certificate of this order was found.
        ValueError: If an argument is out of range.

    Equation:
        [EQ-OPT-SOS-001], [EQ-OPT-SOS-002].

    References:
        [EQ-OPT-SOS-001], [EQ-OPT-SOS-002], [REF-PARRILO-2003],
        [REF-PUTINAR-1993], [REF-PEYRL-PARRILO-2008].

    """
    p = as_polynomial(polynomial, dimension)
    limits = [as_polynomial(g, dimension) for g in inequalities]
    levels = [as_polynomial(h, dimension) for h in equalities]
    target = p - Fraction(bound)
    half = max((q.degree + 1) // 2 for q in (target, *limits, *levels))
    chosen = half if order is None else int(order)
    if chosen < half:
        raise ValueError(f"order must be at least {half}")
    units = PolynomialUnits.of(target, [*limits, *levels], constant=True)
    plain = PolynomialUnits((0,) * dimension, 0, (0,) * len(units.conditions))
    failure = CertificateError("")
    for tried in dict.fromkeys((units, plain)):
        count = len(limits)
        reduced = [
            tried.reduced(q, factor)
            for q, factor in zip(
                [target, *limits, *levels],
                [tried.objective, *tried.conditions],
                strict=True,
            )
        ]
        try:
            found = _searched(
                reduced[0], reduced[1 : 1 + count], reduced[1 + count :], chosen
            )
        except CertificateError as error:
            failure = error
            continue
        proof = restored(found, tried, p, Fraction(bound), limits, levels)
        if proof.verify():
            return proof
        failure = CertificateError("the matrices are too close to singular for a proof")
    raise failure


@_equation("EQ-OPT-SOS-003")
def restored(
    certificate: NonnegativityCertificate,
    units: PolynomialUnits,
    polynomial: Polynomial,
    bound: Fraction,
    inequalities: Sequence[Polynomial],
    equalities: Sequence[Polynomial],
) -> NonnegativityCertificate:
    """Return a certificate for the problem in the units of the user.

    Args:
        certificate: The certificate of the problem without units.
        units: The sizes.
        polynomial: The polynomial of the user.
        bound: Its bound.
        inequalities: The inequalities of the user.
        equalities: The equalities of the user.

    References:
        [EQ-OPT-SOS-003]. All factors are powers of two, so the proof stays exact.

    """
    count = len(inequalities)
    return NonnegativityCertificate(
        polynomial=polynomial,
        bound=bound,
        inequalities=tuple(inequalities),
        equalities=tuple(equalities),
        bases=certificate.bases,
        grams=tuple(
            units.gram(basis, gram, factor)
            for basis, gram, factor in zip(
                certificate.bases,
                certificate.grams,
                (0, *units.conditions[:count]),
                strict=True,
            )
        ),
        factors=tuple(
            units.multiple(q, factor)
            for q, factor in zip(
                certificate.factors, units.conditions[count:], strict=True
            )
        ),
    )


@_equation("EQ-OPT-SOS-001")
@_equation("EQ-OPT-SOS-002")
def _searched(
    target: Polynomial,
    limits: Sequence[Polynomial],
    levels: Sequence[Polynomial],
    order: int,
) -> NonnegativityCertificate:
    """Return exact matrices for a polynomial that is not negative on a set.

    Raises:
        CertificateError: If none was found.

    References:
        [EQ-OPT-SOS-001], [EQ-OPT-SOS-002]. The solution in floating point is rounded
        to rational numbers.

    """
    problem = MomentProblem(target.dimension, limits, levels, order, target)
    outcome, share = _centred(problem, target)
    if not share > 0.0:
        raise CertificateError(
            "no certificate of this order was found; the polynomial may be negative "
            "somewhere, have a zero, or need a higher order"
        )
    for digits in (30, 40, 50):
        grams, factors = _rounded(problem, outcome, share, target, digits)
        if all(map(semidefinite_exactly, grams)):
            return NonnegativityCertificate(
                polynomial=target,
                bound=Fraction(0),
                inequalities=tuple(limits),
                equalities=tuple(levels),
                bases=tuple(map(tuple, problem.bases)),
                grams=grams,
                factors=factors,
            )
    raise CertificateError("the matrices are too close to singular for a proof")


@_equation("EQ-OPT-SOS-001")
def _centred(problem: MomentProblem, target: Polynomial) -> tuple[ConicResult, float]:
    """Find the representation whose matrices are farthest from singular.

    Returns:
        The result and the smallest eigenvalue that all matrices have in common.

    Raises:
        CertificateError: If a monomial cannot be represented.

    References:
        [EQ-OPT-SOS-001]. The dual of ``max t`` with ``Q_i - t I`` semidefinite is
        a problem in the moments with a trace of one.

    """
    size = float(max(map(abs, target.coefficients.values()), default=Fraction(1)))
    cost = [v / size for v in problem.vector(target)]
    rows, cones = problem.rows()
    equality = [[0.0] * len(cost)]
    for basis, entries in zip(problem.bases, problem.blocks, strict=True):
        at = 0
        for j in range(len(basis)):
            for key, value in entries[at].items():
                equality[0][problem.places[key]] += float(value)
            at += len(basis) - j
    for _, _, line in problem.multiples:
        row = [0.0] * len(cost)
        for key, value in line.items():
            row[problem.places[key]] += float(value)
        equality.append(row)
    outcome = solve_conic(
        cost,
        rows,
        [0.0] * len(rows),
        cones,
        equality=equality,
        level=[1.0, *([0.0] * len(problem.multiples))],
    )
    if outcome.status not in ("optimal", "stalled"):
        return outcome, -math.inf
    return outcome, outcome.dual_value * size


@_equation("EQ-OPT-SOS-002")
@_source("REF-PEYRL-PARRILO-2008", where=None, relation="background")
def _rounded(
    problem: MomentProblem,
    outcome: ConicResult,
    share: float,
    target: Polynomial,
    digits: int,
) -> tuple[tuple[Gram, ...], tuple[Polynomial, ...]]:
    """Return rational matrices that satisfy the identity exactly.

    Equation:
        [EQ-OPT-SOS-002].

    References:
        [EQ-OPT-SOS-002], [REF-PEYRL-PARRILO-2008].

    """
    size = float(max(map(abs, target.coefficients.values()), default=Fraction(1)))
    unit = Fraction(1, 2**digits)
    grams: list[list[list[Fraction]]] = []
    block = 0
    for basis in problem.bases:
        if not basis:
            grams.append([])
            continue
        matrix = outcome.multiplier_matrix(block)
        block += 1
        n = len(basis)
        shift = share / size
        grams.append(
            [
                [
                    round(
                        size
                        * (matrix[max(i, j)][min(i, j)] + (shift if i == j else 0.0))
                        / unit
                    )
                    * unit
                    for j in range(n)
                ]
                for i in range(n)
            ]
        )
    tables: list[dict[Index, Fraction]] = [{} for _ in problem.equalities]
    multipliers = outcome.equality_multipliers[1:]
    for (k, shift_index, _), force in zip(problem.multiples, multipliers, strict=True):
        tables[k][shift_index] = -round(size * force / unit) * unit
    factors = tuple(Polynomial(problem.dimension, table) for table in tables)
    # What is missing in the identity goes into the first matrix.
    total = Polynomial(problem.dimension, {})
    for g, basis, gram in zip(problem.weights, problem.bases, grams, strict=True):
        table: dict[Index, Fraction] = {}
        for a, row in zip(basis, gram, strict=True):
            for b, entry in zip(basis, row, strict=True):
                key = tuple(p + q for p, q in zip(a, b, strict=True))
                table[key] = table.get(key, Fraction(0)) + entry
        total = total + Polynomial(problem.dimension, table) * g
    for q, h in zip(factors, problem.equalities, strict=True):
        total = total + q * h
    _balance(problem, grams, tables, target - total)
    factors = tuple(Polynomial(problem.dimension, table) for table in tables)
    return tuple(tuple(map(tuple, gram)) for gram in grams), factors


@_equation("EQ-OPT-SOS-002")
@_source("REF-PEYRL-PARRILO-2008", where=None, relation="background")
def _balance(
    problem: MomentProblem,
    grams: list[list[list[Fraction]]],
    tables: list[dict[Index, Fraction]],
    missing: Polynomial,
) -> None:
    """Change the matrices by the smallest amount that restores the identity.

    Raises:
        CertificateError: If a monomial occurs nowhere in the representation.

    Equation:
        [EQ-OPT-SOS-002].

    References:
        [EQ-OPT-SOS-002], [REF-PEYRL-PARRILO-2008]. An orthogonal projection in
        rational arithmetic.

    """
    pairs: dict[Index, list[tuple[int, int]]] = {}
    for i, a in enumerate(problem.bases[0]):
        for j, b in enumerate(problem.bases[0]):
            key = tuple(p + q for p, q in zip(a, b, strict=True))
            pairs.setdefault(key, []).append((i, j))
    if all(index in pairs for index in missing.coefficients):
        for index, value in missing.coefficients.items():
            spots = pairs[index]
            part = value / len(spots)
            for i, j in spots:
                grams[0][i][j] += part
        return
    # Every entry of every matrix and every coefficient of a factor takes part.
    columns: list[dict[Index, Fraction]] = []
    owners: list[tuple[int, int, int]] = []
    for block, (basis, entries) in enumerate(
        zip(problem.bases, problem.blocks, strict=True)
    ):
        at = 0
        for j in range(len(basis)):
            for i in range(j, len(basis)):
                double = 1 if i == j else 2
                columns.append({k: double * v for k, v in entries[at].items()})
                owners.append((block, i, j))
                at += 1
    for number, (_, _, line) in enumerate(problem.multiples):
        columns.append(line)
        owners.append((-1, number, 0))
    keys = sorted(problem.places)
    if any(index not in problem.places for index in missing.coefficients):
        raise CertificateError("a monomial cannot be balanced")
    normal = [[Fraction(0)] * len(keys) for _ in keys]
    place = {key: i for i, key in enumerate(keys)}
    for column in columns:
        items = [(place[k], v) for k, v in column.items()]
        for i, v in items:
            for j, w in items:
                normal[i][j] += v * w
    solution = solve_exact(
        normal, [missing.coefficients.get(k, Fraction(0)) for k in keys]
    )
    if solution is None:
        raise CertificateError("a monomial cannot be balanced")
    for column, (block, i, j) in zip(columns, owners, strict=True):
        change = sum((v * solution[place[k]] for k, v in column.items()), Fraction(0))
        if block < 0:
            k, shift, _ = problem.multiples[i]
            tables[k][shift] = tables[k].get(shift, Fraction(0)) + change
        else:
            grams[block][i][j] += change
            if i != j:
                grams[block][j][i] += change
