"""Global minima of polynomials with a proof.

The minimum of a polynomial over a set given by polynomials equals the smallest
mean value of the polynomial over all probability measures on the set. The
measures enter through their moments only, and the condition that numbers are
moments is relaxed to semidefinite matrices. This gives a sequence of semidefinite
programs whose values rise to the minimum ([EQ-OPT-MOM-001]). When the moment
matrix has a rank that does not grow, the relaxation is exact and the minimizers
can be read off ([EQ-OPT-MOM-002]). The multipliers of the program give a proof of
the lower bound in rational arithmetic.

Main entry points:
    ``minimize_polynomial``: proved lower bound, minimizers, certificate.

Assumptions:
    Convergence needs a bounded set that says so, for example by a ball or box
    among its inequalities. Without one the method often works, but not always.

Common pitfalls:
    - The effort grows quickly with the number of variables and the order. Six
      variables of degree four are the practical limit here.
    - The sizes of the variables are taken from the coefficients
      ([EQ-OPT-SOS-003]). If the minimum is not found, give them by ``scale``.

References:
    [EQ-OPT-MOM-001], [EQ-OPT-MOM-002], [REF-LASSERRE-2001],
    [REF-HENRION-LASSERRE-2005].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import known_number
from uncertis.numerics.linalg import symmetric_eigen
from uncertis.numerics.linalg.nonsymmetric import eigen_nonsymmetric
from uncertis.numerics.optimize.convex.conic import solve_conic
from uncertis.numerics.optimize.polynomial.algebra import Polynomial
from uncertis.numerics.optimize.polynomial.scaling import PolynomialUnits
from uncertis.numerics.optimize.polynomial.sums_of_squares import (
    CertificateError,
    Given,
    MomentProblem,
    NonnegativityCertificate,
    as_polynomial,
    certify_nonnegative,
    restored,
)

__all__ = ["PolynomialMinimum", "minimize_polynomial"]

Vector = tuple[float, ...]
Index = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class PolynomialMinimum:
    """The global minimum of a polynomial on a set.

    Attributes:
        lower_bound: A number that the polynomial provably does not go below on
            the set, or minus infinity if the proof failed.
        upper_bound: The smallest value at a minimizer that was found, or
            infinity.
        minimizers: Points of the set at which the lower bound is attained up to
            the tolerance; empty if the rank condition does not hold.
        certificate: The proof of the lower bound.
        relaxation: The value of the semidefinite program, a lower bound up to
            the accuracy of its solution.
        order: Its order.

    References:
        [EQ-OPT-MOM-001], [REF-LASSERRE-2001].

    """

    lower_bound: float
    upper_bound: float
    minimizers: tuple[Vector, ...]
    certificate: NonnegativityCertificate | None = field(repr=False)
    relaxation: float
    order: int

    @property
    @_equation("EQ-OPT-MOM-001")
    def gap(self) -> float:
        """Return the difference of the two bounds.

        References:
            [EQ-OPT-MOM-001]. Both bounds enclose the minimum.

        """
        return self.upper_bound - self.lower_bound


@_equation("EQ-OPT-MOM-001")
@_equation("EQ-OPT-MOM-002")
@_source("REF-LASSERRE-2001", where=None, relation="background")
@_source("REF-HENRION-LASSERRE-2005", where=None, relation="background")
def minimize_polynomial(
    objective: Given,
    dimension: int,
    *,
    inequalities: Sequence[Given] = (),
    equalities: Sequence[Given] = (),
    order: int | None = None,
    highest_order: int | None = None,
    scale: Sequence[float] | None = None,
    tolerance: float = 1e-6,
) -> PolynomialMinimum:
    """Minimize a polynomial over the set ``g_i >= 0``, ``h_j = 0``.

    Args:
        objective: A polynomial or a function that computes one.
        dimension: Number of variables.
        inequalities: The ``g_i``.
        equalities: The ``h_j``.
        order: First order of the relaxation; the smallest possible one by
            default.
        highest_order: Last order to try; two more than the first by default.
        scale: Typical sizes of the variables; they are rounded to powers of two. By
            default they follow from the coefficients.
        tolerance: Accepted difference between the bounds, relative to them and to
            the size of the terms.

    Returns:
        The bounds, the minimizers and the certificate of the first order whose
        bounds agree, or of the last order.

    Raises:
        CertificateError: If no order gives a finite bound.
        ValueError: If an argument is out of range or the set is empty.

    Equation:
        [EQ-OPT-MOM-001], [EQ-OPT-MOM-002].

    References:
        [EQ-OPT-MOM-001], [EQ-OPT-MOM-002], [REF-LASSERRE-2001],
        [REF-HENRION-LASSERRE-2005].

    """
    known_number(tolerance, "tolerance")
    p = as_polynomial(objective, dimension)
    limits = [as_polynomial(g, dimension) for g in inequalities]
    levels = [as_polynomial(h, dimension) for h in equalities]
    half = max((q.degree + 1) // 2 for q in (p, *limits, *levels))
    first = half if order is None else int(order)
    if first < half:
        raise ValueError(f"order must be at least {half}")
    last = first + 2 if highest_order is None else int(highest_order)
    given = None
    if scale is not None:
        if len(scale) != dimension or min(scale) <= 0.0:
            raise ValueError("scale needs one positive number per variable")
        given = [round(math.log2(v)) for v in scale]
    units = PolynomialUnits.of(p, [*limits, *levels], constant=False, sizes=given)
    sizes = [Fraction(2) ** k for k in units.variables]
    scaled = units.reduced(p, units.objective)
    conditions = [
        units.reduced(q, factor)
        for q, factor in zip([*limits, *levels], units.conditions, strict=True)
    ]
    set_scaled, held_scaled = conditions[: len(limits)], conditions[len(limits) :]
    best: PolynomialMinimum | None = None
    for current in range(first, max(first, last) + 1):
        found = _relaxed(scaled, set_scaled, held_scaled, current, sizes, tolerance)
        if found is None:
            continue
        if best is not None:
            # Each order may contribute the better bound on its side.
            low = found if found.lower_bound >= best.lower_bound else best
            high = found if found.upper_bound <= best.upper_bound else best
            found = PolynomialMinimum(
                lower_bound=low.lower_bound,
                upper_bound=high.upper_bound,
                minimizers=high.minimizers,
                certificate=low.certificate,
                relaxation=max(found.relaxation, best.relaxation),
                order=found.order,
            )
        best = found
        if found.gap < math.inf and found.gap <= tolerance * (
            1.0 + abs(found.upper_bound)
        ):
            break
    if best is None:
        raise CertificateError("no relaxation up to the highest order is bounded")
    certificate = best.certificate
    size = 2.0**units.objective
    if certificate is not None:
        bound = certificate.bound * Fraction(size)
        certificate = restored(certificate, units, p, bound, limits, levels)
    return PolynomialMinimum(
        lower_bound=best.lower_bound * size,
        upper_bound=best.upper_bound * size,
        minimizers=best.minimizers,
        certificate=certificate,
        relaxation=best.relaxation * size,
        order=best.order,
    )


@_equation("EQ-OPT-MOM-001")
def _relaxed(
    p: Polynomial,
    limits: Sequence[Polynomial],
    levels: Sequence[Polynomial],
    order: int,
    sizes: Sequence[Fraction],
    tolerance: float,
) -> PolynomialMinimum | None:
    """Solve one relaxation and prove its bound.

    Returns:
        ``None`` if the relaxation has no finite value.

    Raises:
        ValueError: If the set is empty.

    References:
        [EQ-OPT-MOM-001]. The moments of a probability measure are the unknowns.

    """
    n = p.dimension
    problem = MomentProblem(n, limits, levels, order)
    size = float(max(map(abs, p.coefficients.values()), default=Fraction(1)))
    cost = [v / size for v in problem.vector(p)]
    rows, cones = problem.rows()
    one = problem.places[(0,) * n]
    equality = [[float(i == one) for i in range(len(cost))]]
    for _, _, line in problem.multiples:
        row = [0.0] * len(cost)
        for key, entry in line.items():
            row[problem.places[key]] += float(entry)
        equality.append(row)
    outcome = solve_conic(
        cost,
        rows,
        [0.0] * len(rows),
        cones,
        equality=equality,
        level=[1.0, *([0.0] * (len(equality) - 1))],
    )
    if outcome.status == "primal_infeasible":
        raise ValueError("the set is empty: its relaxation has no moments")
    if outcome.status == "dual_infeasible" or outcome.residual > 1e-3:
        return None
    value = outcome.dual_value * size
    certificate = None
    lower = -math.inf
    step = 1e-8
    while step < 1e-2:
        # A little room below the optimum makes the matrices regular.
        bound = value - step * (1.0 + abs(value) + size)
        try:
            certificate = certify_nonnegative(
                p,
                n,
                inequalities=limits,
                equalities=levels,
                bound=bound,
                order=order,
            )
        except CertificateError:
            step *= 10.0
            continue
        lower = bound
        break
    points = _minimizers(problem, outcome.x)
    kept = []
    upper = math.inf
    slack = math.sqrt(tolerance)
    for point in points:
        x = _polished(p, point) if not limits and not levels else point
        if all(float(g(x)) >= -slack for g in limits) and all(
            abs(float(h(x))) <= slack for h in levels
        ):
            height = float(p(x))
            if height <= value + slack * (1.0 + abs(value)):
                kept.append(tuple(v * float(s) for v, s in zip(x, sizes, strict=True)))
                upper = min(upper, height)
    return PolynomialMinimum(
        lower_bound=lower,
        upper_bound=upper,
        minimizers=tuple(kept),
        certificate=certificate,
        relaxation=value,
        order=order,
    )


@_equation("EQ-OPT-MOM-002")
@_source("REF-HENRION-LASSERRE-2005", where=None, relation="background")
def _minimizers(problem: MomentProblem, moments: Sequence[float]) -> list[list[float]]:
    """Return the points of an atomic measure from its moments.

    Returns:
        An empty list if the rank condition fails.

    Equation:
        [EQ-OPT-MOM-002].

    References:
        [EQ-OPT-MOM-002], [REF-HENRION-LASSERRE-2005].

    """
    n = problem.dimension
    sets = [*problem.weights[1:], *problem.equalities]
    step = max([1, *((g.degree + 1) // 2 for g in sets)])
    for order in range(problem.order, step - 1, -1):
        # The highest moments are often not determined; a smaller matrix may
        # satisfy the rank condition when the full one does not.
        basis = [a for a in problem.bases[0] if sum(a) <= order]
        matrix = [
            [
                moments[problem.places[tuple(p + q for p, q in zip(a, b, strict=True))]]
                for b in basis
            ]
            for a in basis
        ]
        values, vectors = symmetric_eigen(tuple(map(tuple, matrix)))
        top = max(values)
        kept = [k for k, v in enumerate(values) if v > 1e-5 * top]
        inner = [i for i, a in enumerate(basis) if sum(a) <= order - step]
        small = symmetric_eigen(
            tuple(tuple(matrix[i][j] for j in inner) for i in inner)
        )[0]
        if sum(v > 1e-5 * top for v in small) == len(kept):
            return _atoms(basis, vectors, values, kept, n)
    return []


@_equation("EQ-OPT-MOM-002")
@_source("REF-HENRION-LASSERRE-2005", where=None, relation="background")
def _atoms(
    basis: Sequence[Index],
    vectors: Sequence[Sequence[float]],
    values: Sequence[float],
    kept: Sequence[int],
    n: int,
) -> list[list[float]]:
    """Return the atoms of a measure from a moment matrix with a flat rank.

    The rows of a factor of the matrix that generate the others define matrices
    of multiplication by each variable; their common eigenvectors belong to the
    atoms.

    Equation:
        [EQ-OPT-MOM-002].

    References:
        [EQ-OPT-MOM-002], [REF-HENRION-LASSERRE-2005].

    """
    count = len(basis)
    top = max(values)
    rank = len(kept)
    # Column echelon form of M = V V': the pivot rows become a unit matrix.
    table = [[vectors[i][k] * math.sqrt(values[k]) for k in kept] for i in range(count)]
    pivots: list[int] = []
    for i in range(count):
        at = len(pivots)
        if at == rank:
            break
        k = max(range(at, rank), key=lambda j: abs(table[i][j]))
        pivot = table[i][k]
        if abs(pivot) < 1e-3 * math.sqrt(top):
            continue
        for row in table:
            row[at], row[k] = row[k], row[at]
            row[at] /= pivot
        for j in range(rank):
            factor = table[i][j]
            if j != at and factor:
                for row in table:
                    row[j] -= factor * row[at]
        pivots.append(i)
    if len(pivots) < rank:
        return []
    places = {a: i for i, a in enumerate(basis)}
    maps = []
    for axis in range(n):
        lines = []
        for i in pivots:
            moved = tuple(v + (j == axis) for j, v in enumerate(basis[i]))
            if moved not in places:
                return []
            lines.append(table[places[moved]])
        maps.append(lines)
    if rank == 1:
        return [[maps[axis][0][0] for axis in range(n)]]
    # A combination with unequal weights separates the points.
    weights = [math.sqrt(2.0 + 3.0 * axis) / (1.0 + axis) for axis in range(n)]
    mixed = [
        [
            math.fsum(w * maps[axis][i][j] for axis, w in enumerate(weights))
            for j in range(rank)
        ]
        for i in range(rank)
    ]
    points = []
    roots, columns = eigen_nonsymmetric(mixed)
    for root, column in zip(roots, columns, strict=True):
        if abs(root.imag) > 1e-4 * (1.0 + abs(root)):
            return []
        w = [v.real for v in column]
        norm = math.fsum(v * v for v in w)
        points.append(
            [
                math.fsum(
                    a * math.fsum(m * b for m, b in zip(row, w, strict=True))
                    for a, row in zip(w, maps[axis], strict=True)
                )
                / norm
                for axis in range(n)
            ]
        )
    return points


@_equation("EQ-OPT-MOM-001")
def _polished(p: Polynomial, start: Sequence[float]) -> list[float]:
    """Improve a free minimizer by Newton's method.

    References:
        [EQ-OPT-MOM-001]. The gradient vanishes at a free minimum.

    """
    n = p.dimension
    slopes = [p.derivative(i) for i in range(n)]
    bends = [[slope.derivative(j) for j in range(n)] for slope in slopes]
    x = [float(v) for v in start]
    for _ in range(6):
        gradient = [float(g(x)) for g in slopes]
        matrix = tuple(tuple(float(h(x)) for h in row) for row in bends)
        values, vectors = symmetric_eigen(matrix)
        if min(values) <= 1e-8 * max(1e-300, max(map(abs, values))):
            return x
        parts = [
            math.fsum(vectors[i][k] * gradient[i] for i in range(n)) / values[k]
            for k in range(n)
        ]
        move = [math.fsum(vectors[i][k] * parts[k] for k in range(n)) for i in range(n)]
        trial = [a - b for a, b in zip(x, move, strict=True)]
        if float(p(trial)) > float(p(x)) + 1e-12 * (1.0 + abs(float(p(x)))):
            return x
        x = trial
    return x
