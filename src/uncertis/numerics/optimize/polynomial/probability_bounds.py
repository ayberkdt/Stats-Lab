"""Bounds on probabilities that hold for every distribution with given moments.

Often only a mean, a covariance or a few higher moments of a load or an error are
known. The inequality of Chebyshev then bounds the probability of an event, and
it does so for every distribution. This module computes the best bound of this
kind for any event and any support that polynomials describe, from any number of
moments ([EQ-OPT-MOM-003]). The answer is a polynomial ``q`` with ``q >= 1`` on
the event and ``q >= 0`` on the support; its mean, which the moments give, is the
bound. Both inequalities are proved in rational arithmetic.

If the moments are known with an error, or if there are many of them, the program with
exact numbers is not suited. For a bounded quantity ``bound_exceedance`` takes mean
values of Chebyshev polynomials as intervals and finds the polynomial with a linear
program ([EQ-OPT-MOM-004]).

Main entry points:
    ``bound_probability``: an upper bound with its polynomial and two proofs.
    ``bound_exceedance``: the same for ``P(y >= level)`` with ``y`` from -1 to 1 and
        moments that are intervals.

Assumptions:
    The moments are exact. A bound from estimated moments is a statement about
    distributions with those numbers.

Common pitfalls:
    - All moments up to twice the order are needed.
    - A lower bound of ``P(A)`` is one minus an upper bound for the complement,
      which must again be described by polynomial inequalities.

References:
    [EQ-OPT-MOM-003], [EQ-OPT-MOM-004], [REF-BERTSIMAS-POPESCU-2005],
    [REF-LASSERRE-2001].

"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.optimize.convex.conic import solve_conic, solve_linear_program
from uncertis.numerics.optimize.polynomial.algebra import Polynomial, monomials
from uncertis.numerics.optimize.polynomial.sums_of_squares import (
    CertificateError,
    Given,
    MomentProblem,
    NonnegativityCertificate,
    as_polynomial,
    certify_nonnegative,
    semidefinite_exactly,
    substituted,
)
from uncertis.numerics.verified import Interval, smallest_value

__all__ = ["ProbabilityBound", "bound_exceedance", "bound_probability"]

Index = tuple[int, ...]


@dataclass(frozen=True, slots=True)
class ProbabilityBound:
    """An upper bound of a probability for all distributions with given moments.

    Attributes:
        value: The bound, rounded up.
        exact: The bound as a rational number.
        polynomial: ``q``, not smaller than one on the event and not negative on
            the support.
        on_event: The proof of ``q - 1 >= 0`` on the event.
        on_support: The proof of ``q >= 0`` on the support.

    References:
        [EQ-OPT-MOM-003], [REF-BERTSIMAS-POPESCU-2005].

    """

    value: float
    exact: Fraction
    polynomial: Polynomial
    on_event: NonnegativityCertificate = field(repr=False)
    on_support: NonnegativityCertificate = field(repr=False)

    @_equation("EQ-OPT-MOM-003")
    def verify(self) -> bool:
        """Check both proofs in rational arithmetic.

        References:
            [EQ-OPT-MOM-003]. The two certificates belong to the same polynomial.

        """
        return (
            self.on_event.polynomial == self.polynomial
            and self.on_event.bound >= 1
            and self.on_support.polynomial == self.polynomial
            and self.on_support.bound >= 0
            and self.on_event.verify()
            and self.on_support.verify()
        )


@_equation("EQ-OPT-MOM-003")
def _mean(polynomial: Polynomial, moments: Mapping[Index, Fraction]) -> Fraction:
    """Return the mean value of a polynomial from the moments.

    References:
        [EQ-OPT-MOM-003]. The mean is linear in the moments.

    """
    return sum(
        (v * moments[k] for k, v in polynomial.coefficients.items()), Fraction(0)
    )


@_equation("EQ-OPT-MOM-003")
@_source("REF-BERTSIMAS-POPESCU-2005", where=None, relation="background")
@_source("REF-LASSERRE-2001", where=None, relation="background")
def bound_probability(
    moments: Mapping[Index, float | Fraction],
    event: Sequence[Given],
    *,
    support: Sequence[Given] = (),
    order: int | None = None,
    certificate_order: int | None = None,
) -> ProbabilityBound:
    """Return the best upper bound of ``P(X in A)`` from moments.

    Args:
        moments: ``E[x^a]`` by exponents, for all degrees up to twice the order.
            The moment of degree zero may be left out.
        event: Polynomials ``g_i``; the event is the set where all of them are
            not negative.
        support: Polynomials that are not negative wherever ``X`` can lie; none
            for the whole space.
        order: Half of the largest degree of the moments to use; as large as the
            moments allow by default.
        certificate_order: Half of the largest degree in the two proofs. By default
            it is ``order``, and one more if event and support have several
            inequalities, whose products are needed then. More than that seldom
            lowers the bound.

    Returns:
        The bound with its proof.

    Raises:
        CertificateError: If no bound could be proved.
        ValueError: If a moment is missing or no distribution has these moments.

    Equation:
        [EQ-OPT-MOM-003].

    References:
        [EQ-OPT-MOM-003], [REF-BERTSIMAS-POPESCU-2005], [REF-LASSERRE-2001].

    """
    if not moments:
        raise ValueError("moments must not be empty")
    n = len(next(iter(moments)))
    known = {tuple(k): Fraction(v) for k, v in moments.items()}
    known.setdefault((0,) * n, Fraction(1))
    if known[(0,) * n] != 1:
        raise ValueError("the moment of degree zero must be one")
    largest = 0
    while all(a in known for a in monomials(n, largest + 1, largest + 1)):
        largest += 1
    half = largest // 2 if order is None else int(order)
    if half < 1 or 2 * half > largest:
        raise ValueError("all moments up to twice the order are needed")
    inside = [as_polynomial(g, n) for g in event]
    everywhere = [as_polynomial(g, n) for g in support]
    if not inside:
        raise ValueError("event needs at least one inequality")
    least = max(half, *((g.degree + 1) // 2 for g in (*inside, *everywhere)))
    if certificate_order is None:
        proof = max(least, half + int(len(inside) + len(everywhere) > 1))
    else:
        proof = int(certificate_order)
        if proof < least:
            raise ValueError(f"certificate_order must be at least {least}")
    # Center and scale the variables by numbers that are exact in binary.
    centers, sizes = [], []
    for i in range(n):
        first = known[tuple(int(j == i) for j in range(n))]
        second = known[tuple(2 * int(j == i) for j in range(n))]
        spread = float(second - first * first)
        if spread < 0.0:
            raise ValueError("no distribution has these moments")
        size = Fraction(2) ** round(math.log2(max(spread, 1e-30)) / 2.0)
        sizes.append(size)
        centers.append(Fraction(round(first / size * 2**20), 2**20) * size)
    outer = [
        s * Polynomial.variable(n, i) + c
        for i, (s, c) in enumerate(zip(sizes, centers, strict=True))
    ]
    inner = [
        (Polynomial.variable(n, i) - c) / s
        for i, (s, c) in enumerate(zip(sizes, centers, strict=True))
    ]
    scaled = {
        a: _mean(Polynomial(n, {a: 1}).composed(inner), known)
        for a in monomials(n, 2 * half)
    }
    event_scaled = [_unit(g.composed(outer)) for g in inside]
    support_scaled = [_unit(g.composed(outer)) for g in everywhere]
    q, direct = _dual_polynomial(scaled, event_scaled, support_scaled, half, proof)
    room = Fraction(1, 10**8)
    while room < Fraction(1, 50):
        lifted = q * (1 + room) + room
        try:
            on_event = certify_nonnegative(
                lifted,
                n,
                inequalities=[*event_scaled, *support_scaled],
                bound=1,
                order=proof,
            )
            on_support = (
                certify_nonnegative(lifted, n, inequalities=support_scaled, order=proof)
                if direct is None
                else _lifted(direct, lifted, room)
            )
        except CertificateError:
            room *= 10
            continue
        break
    else:
        raise CertificateError("the bound could not be proved on the event")
    value = _mean(lifted, scaled)
    back = lifted.composed(inner)
    limits = [g.composed(inner) for g in (*event_scaled, *support_scaled)]
    count = len(event_scaled)
    found = ProbabilityBound(
        value=min(1.0, math.nextafter(float(value), math.inf)),
        exact=value,
        polynomial=back,
        on_event=substituted(on_event, inner, back, limits, ()),
        on_support=substituted(on_support, inner, back, limits[count:], ()),
    )
    if not found.verify():
        raise CertificateError("the bound could not be proved")
    return found


@_equation("EQ-OPT-MOM-003")
def _unit(g: Polynomial) -> Polynomial:
    """Return an inequality divided by a power of two near its largest entry.

    References:
        [EQ-OPT-MOM-003]. A positive factor does not change the set.

    """
    top = max(map(abs, g.coefficients.values()), default=Fraction(1))
    return g / Fraction(2) ** round(math.log2(top))


@_equation("EQ-OPT-MOM-003")
def _lifted(
    certificate: NonnegativityCertificate, polynomial: Polynomial, room: Fraction
) -> NonnegativityCertificate:
    """Return the certificate of ``(1 + r) q + r`` from that of ``q``.

    References:
        [EQ-OPT-MOM-003]. The matrices are scaled and a square is added.

    """
    grams = [
        [[(1 + room) * v for v in row] for row in gram] for gram in certificate.grams
    ]
    grams[0][0][0] += room
    return NonnegativityCertificate(
        polynomial=polynomial,
        bound=Fraction(0),
        inequalities=certificate.inequalities,
        equalities=(),
        bases=certificate.bases,
        grams=tuple(tuple(map(tuple, gram)) for gram in grams),
        factors=(),
    )


@_equation("EQ-OPT-MOM-003")
def _dual_polynomial(
    moments: Mapping[Index, Fraction],
    event: Sequence[Polynomial],
    support: Sequence[Polynomial],
    order: int,
    proof: int,
) -> tuple[Polynomial, NonnegativityCertificate | None]:
    """Return the polynomial of the bound and its proof on the support.

    The proof is ``None`` if its degree is higher than that of the known moments;
    the terms of higher degree cancel only up to rounding errors then.

    Raises:
        ValueError: If no distribution has the moments.
        CertificateError: If the program could not be solved.

    References:
        [EQ-OPT-MOM-003]. The part of the measure on the event is the unknown;
        its multipliers on the support give the polynomial.

    """
    n = len(next(iter(moments)))
    part = MomentProblem(n, [*event, *support], (), proof)
    rest = MomentProblem(n, support, (), proof if support else order)
    # Known moments of the rest are differences; higher ones are unknowns.
    places = dict(part.places)
    unknown: dict[Index, int] = {}
    for key in rest.places:
        if sum(key) > 2 * order:
            unknown[key] = len(places) + len(unknown)
    size = len(places) + len(unknown)
    rows, cones = part.rows()
    table = [[0.0] * size for _ in rows]
    for line, row in zip(table, rows, strict=True):
        for key, j in part.places.items():
            line[places[key]] = row[j]
    right = [0.0] * len(table)
    more, others = rest.rows()
    for row in more:
        line = [0.0] * size
        level = 0.0
        for key, j in rest.places.items():
            if not row[j]:
                continue
            if key in unknown:
                line[unknown[key]] = row[j]
            else:
                line[places[key]] = -row[j]
                level -= row[j] * float(moments[key])
        table.append(line)
        right.append(level)
    cost = [0.0] * size
    cost[places[(0,) * n]] = -1.0
    outcome = solve_conic(cost, table, right, [*cones, *others])
    if outcome.status == "primal_infeasible":
        raise ValueError("no distribution has these moments on the support")
    if outcome.status == "dual_infeasible" or outcome.residual > 1e-4:
        raise CertificateError("the program for the bound could not be solved")
    grams = []
    unit = Fraction(1, 2**40)
    for block, basis in enumerate(rest.bases):
        matrix = outcome.multiplier_matrix(len(cones) + block)
        count = len(basis)
        shift = Fraction(0)
        # A monomial with a vanishing square is left out exactly.
        top = max((matrix[i][i] for i in range(count)), default=0.0)
        used = [matrix[i][i] > 1e-7 * max(top, 1e-3) for i in range(count)]
        while True:
            gram = tuple(
                tuple(
                    round(matrix[max(i, j)][min(i, j)] / unit) * unit
                    + (shift if i == j else 0)
                    if used[i] and used[j]
                    else Fraction(0)
                    for j in range(count)
                )
                for i in range(count)
            )
            if semidefinite_exactly(gram):
                break
            shift = max(Fraction(1, 10**11), 4 * shift)
        grams.append(gram)
    draft = NonnegativityCertificate(
        polynomial=Polynomial(n, {}),
        bound=Fraction(0),
        inequalities=tuple(support),
        equalities=(),
        bases=tuple(map(tuple, rest.bases)),
        grams=tuple(grams),
        factors=(),
    )
    q = draft.square_sum(0)
    for k, g in enumerate(support):
        q = q + draft.square_sum(k + 1) * g
    if unknown:
        known = {a: v for a, v in q.coefficients.items() if sum(a) <= 2 * order}
        return Polynomial(n, known), None
    return q, NonnegativityCertificate(
        polynomial=q,
        bound=Fraction(0),
        inequalities=draft.inequalities,
        equalities=(),
        bases=draft.bases,
        grams=draft.grams,
        factors=(),
    )


@_equation("EQ-OPT-MOM-004")
@_source("REF-BERTSIMAS-POPESCU-2005", where=None, relation="background")
def bound_exceedance(means: Sequence[Interval], level: float) -> float:
    """Return an upper bound of ``P(y >= level)`` for a quantity between -1 and 1.

    Args:
        means: Enclosures of the mean values of the Chebyshev polynomials
            ``T_0(y), T_1(y), ..., T_n(y)``. The first one is the total probability.
        level: The level.

    Returns:
        A proved bound. With exact mean values it is close to the best one that holds
        for all laws with these values.

    Raises:
        ValueError: If there are fewer than two mean values.

    Equation:
        [EQ-OPT-MOM-004].

    References:
        [EQ-OPT-MOM-004], [REF-BERTSIMAS-POPESCU-2005]. A linear program gives a
        polynomial that is above the indicator at some points. Its smallest value
        between the points is bounded, and what is missing is added.

    """
    n = len(means) - 1
    if n < 1:
        raise ValueError("at least two mean values are needed")
    total = max(0.0, means[0].hi)
    if level <= -1.0:
        return total
    if level > 1.0:
        return 0.0
    count = 5 * n
    points = {math.cos(math.pi * i / count) for i in range(count + 1)} | {level}
    middle = [v.midpoint for v in means]
    doubt = [v.radius for v in means]
    best = total
    for _ in range(8):
        rows, limits = [], []
        for y in sorted(points):
            angle = math.acos(max(-1.0, min(1.0, y)))
            wave = [-math.cos(k * angle) for k in range(n + 1)]
            rows.append(wave + [0.0] * n)
            limits.append(-1.0 if y >= level else 0.0)
        # The absolute values of the coefficients multiply the errors of the moments.
        for k in range(1, n + 1):
            for sign in (1.0, -1.0):
                row = [0.0] * (2 * n + 1)
                row[k], row[n + k] = sign, -1.0
                rows.append(row)
                limits.append(0.0)
        found = solve_linear_program(
            middle + doubt[1:], upper=rows, upper_level=limits, tolerance=1e-9
        )
        numbers = [float(v) for v in found.x[: n + 1]]
        if not all(map(math.isfinite, numbers)):
            break
        missing, low = 0.0, []
        for start, goal in ((-1.0, 0.0), (level, 1.0)):
            floor, places = smallest_value(numbers, start, 1.0)
            missing = max(missing, goal - floor)
            low += [y for value, y in places if value < goal + 1e-3]
        mean = math.fsum(m * c for m, c in zip(middle, numbers, strict=True))
        mean += math.fsum(r * abs(c) for r, c in zip(doubt, numbers, strict=True))
        size = math.fsum(map(abs, numbers))
        value = (mean + missing * total + 1e-15 * size) * (1.0 + 1e-15)
        best = min(best, max(0.0, value))
        if missing <= 1e-3 * max(best, 1e-9):
            break
        points.update(low)
    return best
