"""Proofs of stability for polynomial systems.

An equilibrium is asymptotically stable if a function ``V`` is positive around it
and falls along every solution. For a polynomial system and a polynomial ``V``
both conditions are statements about the sign of polynomials, and a semidefinite
program searches for ``V`` and for the proofs at once ([EQ-DYN-STAB-001]). The
result is checked in rational arithmetic, so that it is a theorem about the given
equations and not a numerical impression. With a level set of ``V`` the same
technique proves how large a disturbance the system forgets
([EQ-DYN-STAB-002]).

Main entry points:
    ``find_lyapunov_function``: global stability, or stability in a region.
    ``region_of_attraction``: a level set from which every solution returns.

Assumptions:
    The equilibrium lies at the origin, and the field is a polynomial there.
    Other fields can be replaced by a polynomial plus a bounded error.

Common pitfalls:
    - A stable system may have no polynomial ``V`` of the chosen degree.
    - The region is an inner estimate that depends on ``V``.

References:
    [EQ-DYN-STAB-001], [EQ-DYN-STAB-002], [REF-PARRILO-2003],
    [REF-PAPACHRISTODOULOU-PRAJNA-2002].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.linalg import solve_continuous_lyapunov
from uncertis.numerics.optimize.convex.cones import Cone
from uncertis.numerics.optimize.convex.conic import solve_conic
from uncertis.numerics.optimize.polynomial.algebra import Polynomial, monomials
from uncertis.numerics.optimize.polynomial.sums_of_squares import (
    CertificateError,
    Given,
    MomentProblem,
    NonnegativityCertificate,
    as_polynomial,
    certify_nonnegative,
)

__all__ = [
    "AttractionRegion",
    "LyapunovCertificate",
    "find_lyapunov_function",
    "region_of_attraction",
]

Index = tuple[int, ...]
Field = Callable[[Sequence[Any]], Sequence[Any]]


@_equation("EQ-DYN-STAB-001")
def _polynomials(rhs: Field, dimension: int) -> tuple[Polynomial, ...]:
    """Return the components of a field as exact polynomials.

    Raises:
        TypeError: If a component is not a polynomial.
        ValueError: If the origin is no equilibrium.

    References:
        [EQ-DYN-STAB-001]. The field is recorded once per component.

    """
    found = tuple(
        Polynomial.from_function(lambda x, i=i: rhs(x)[i], dimension)  # type: ignore[misc]
        for i in range(dimension)
    )
    if any((0,) * dimension in f.coefficients for f in found):
        raise ValueError("the origin is not an equilibrium")
    return found


@_equation("EQ-DYN-STAB-001")
def _rate(function: Polynomial, rates: Sequence[Polynomial]) -> Polynomial:
    """Return the rate of a function along the solutions.

    References:
        [EQ-DYN-STAB-001]. ``V' = sum_i V_(x_i) f_i``.

    """
    total = Polynomial(function.dimension, {})
    for i, f in enumerate(rates):
        total = total + function.derivative(i) * f
    return total


@_equation("EQ-DYN-STAB-001")
def vanishes_only_at_origin(certificate: NonnegativityCertificate) -> bool:
    """Return whether the first square is zero at the origin only.

    That is so when its matrix is positive definite and its monomials contain a
    power of every single variable.

    References:
        [EQ-DYN-STAB-001]. The pivots of an exact elimination are positive.

    """
    n = certificate.polynomial.dimension
    basis = certificate.bases[0]
    alone = {
        next(i for i, k in enumerate(a) if k)
        for a in basis
        if sum(1 for k in a if k) == 1
    }
    rows = [list(row) for row in certificate.grams[0]]
    for k in range(len(rows)):
        pivot = rows[k][k]
        if pivot <= 0:
            return False
        for i in range(k + 1, len(rows)):
            factor = rows[i][k] / pivot
            if factor:
                rows[i] = [
                    u - factor * v for u, v in zip(rows[i], rows[k], strict=True)
                ]
    return len(alone) == n


@dataclass(frozen=True, slots=True)
class LyapunovCertificate:
    """A Lyapunov function with the proofs of its two properties.

    Attributes:
        function: ``V``.
        rates: The field ``f`` as polynomials.
        region: Polynomials ``g_i``; the rate is negative where all of them are
            not negative. Empty for a global statement.
        positive: Proof of ``V >= 0`` with a first square that vanishes at the
            origin only.
        decreasing: The same for ``-V'`` in the region.

    References:
        [EQ-DYN-STAB-001], [REF-PAPACHRISTODOULOU-PRAJNA-2002].

    """

    function: Polynomial
    rates: tuple[Polynomial, ...]
    region: tuple[Polynomial, ...]
    positive: NonnegativityCertificate = field(repr=False)
    decreasing: NonnegativityCertificate = field(repr=False)

    @property
    @_equation("EQ-DYN-STAB-001")
    def is_global(self) -> bool:
        """Return whether every solution tends to the origin.

        References:
            [EQ-DYN-STAB-001]. No equation is evaluated.

        """
        return not self.region

    @_equation("EQ-DYN-STAB-001")
    def verify(self) -> bool:
        """Check the theorem in rational arithmetic.

        References:
            [EQ-DYN-STAB-001]. The rate of ``V`` is formed again from the field.

        """
        return (
            self.positive.polynomial == self.function
            and self.decreasing.polynomial == -_rate(self.function, self.rates)
            and self.positive.bound == 0
            and self.decreasing.bound == 0
            and not self.positive.inequalities
            and not self.positive.equalities
            and not self.decreasing.equalities
            and self.decreasing.inequalities == self.region
            and self.positive.verify()
            and self.decreasing.verify()
            and vanishes_only_at_origin(self.positive)
            and vanishes_only_at_origin(self.decreasing)
        )


@_equation("EQ-DYN-STAB-001")
@_source("REF-PARRILO-2003", where=None, relation="background")
@_source("REF-PAPACHRISTODOULOU-PRAJNA-2002", where=None, relation="background")
def find_lyapunov_function(
    rhs: Field,
    dimension: int,
    *,
    degree: int = 2,
    region: Sequence[Given] = (),
    order: int | None = None,
) -> LyapunovCertificate:
    """Search for a Lyapunov function and prove its properties.

    Args:
        rhs: The field ``f(x)`` of ``x' = f(x)`` with ``f(0) = 0``.
        dimension: Number of states.
        degree: Degree of the function, an even number.
        region: Polynomials that are not negative in the region where the function
            has to fall; none for a global statement.
        order: Half of the degree of the proof for the rate; the smallest possible
            one by default.

    Returns:
        The function with its proofs. Without a region the origin is globally
        asymptotically stable.

    Raises:
        CertificateError: If no function of this degree was found.
        ValueError: If the degree is odd or the origin is no equilibrium.

    Equation:
        [EQ-DYN-STAB-001].

    References:
        [EQ-DYN-STAB-001], [REF-PARRILO-2003],
        [REF-PAPACHRISTODOULOU-PRAJNA-2002].

    """
    if degree < 2 or degree % 2:
        raise ValueError("degree must be an even number of at least two")
    n = dimension
    rates = _polynomials(rhs, n)
    limits = [as_polynomial(g, n) for g in region]
    terms = monomials(n, degree, 2)
    slopes = [_rate(Polynomial(n, {a: 1}), rates) for a in terms]
    top = max(
        max((s.degree for s in slopes), default=2), *(g.degree for g in limits), 2
    )
    half = (top + 1) // 2 if order is None else int(order)
    generic = Polynomial(n, dict.fromkeys(terms, 1))
    occurring = Polynomial(n, {k: 1 for s in slopes for k in s.coefficients})
    first = MomentProblem(n, (), (), degree // 2, generic)
    second = MomentProblem(n, limits, (), half, occurring)
    values = _candidate(terms, slopes, first, second)
    size = max(map(abs, values))
    if size == 0.0:
        raise CertificateError("no Lyapunov function of this degree was found")
    for digits in (16, 24, 32):
        unit = Fraction(1, 2**digits)
        function = Polynomial(
            n,
            {
                a: round(v / size / unit) * unit
                for a, v in zip(terms, values, strict=True)
            },
        )
        try:
            return _proved(function, rates, limits, half)
        except CertificateError:
            continue
    raise CertificateError("no Lyapunov function of this degree was found")


@_equation("EQ-DYN-STAB-001")
def _candidate(
    terms: Sequence[Index],
    slopes: Sequence[Polynomial],
    first: MomentProblem,
    second: MomentProblem,
) -> list[float]:
    """Return the coefficients of a function from the semidefinite program.

    Raises:
        CertificateError: If the program has no solution with regular matrices.

    References:
        [EQ-DYN-STAB-001]. The coefficients are multipliers of the dual problem,
        whose unknowns are two sets of moments.

    """
    # Unknowns: the common shift, the moments of V and those of the rate. A
    # monomial that no square can produce gets a free unknown of its own, which
    # makes its coefficient vanish.
    above, below = dict(first.places), dict(second.places)
    for a in terms:
        above.setdefault(a, len(above))
    for slope in slopes:
        for key in slope.coefficients:
            below.setdefault(key, len(below))
    offset = 1 + len(above)
    size = offset + len(below)
    rows: list[list[float]] = []
    cones: list[Cone] = []
    trace = [0.0] * size
    for problem, start in ((first, 1), (second, offset)):
        table, blocks = problem.rows()
        at = 0
        for cone in blocks:
            for j in range(cone.size):
                for i in range(j, cone.size):
                    line = [0.0] * size
                    line[start : start + len(problem.places)] = table[at]
                    if i == j:
                        line[0] = -1.0
                        trace = [a - b for a, b in zip(trace, line, strict=True)]
                    rows.append(line)
                    at += 1
        cones += blocks
    equality = [trace]
    for a, slope in zip(terms, slopes, strict=True):
        line = [0.0] * size
        line[1 + above[a]] = 1.0
        for key, value in slope.coefficients.items():
            line[offset + below[key]] -= float(value)
        equality.append(line)
    outcome = solve_conic(
        [1.0, *([0.0] * (size - 1))],
        rows,
        [0.0] * len(rows),
        cones,
        equality=equality,
        level=[1.0, *([0.0] * len(terms))],
    )
    if outcome.status in ("primal_infeasible", "dual_infeasible") or not (
        outcome.dual_value > 1e-9
    ):
        raise CertificateError("no Lyapunov function of this degree was found")
    return list(outcome.equality_multipliers[1:])


@_equation("EQ-DYN-STAB-001")
def _proved(
    function: Polynomial,
    rates: tuple[Polynomial, ...],
    limits: Sequence[Polynomial],
    order: int,
) -> LyapunovCertificate:
    """Return the proofs for a given function.

    Raises:
        CertificateError: If one of them fails.

    References:
        [EQ-DYN-STAB-001]. Both certificates are checked from the field.

    """
    found = LyapunovCertificate(
        function=function,
        rates=rates,
        region=tuple(limits),
        positive=certify_nonnegative(function, function.dimension),
        decreasing=certify_nonnegative(
            -_rate(function, rates),
            function.dimension,
            inequalities=limits,
            order=order,
        ),
    )
    if not found.verify():
        raise CertificateError("the proof did not pass its check")
    return found


@dataclass(frozen=True, slots=True)
class AttractionRegion:
    """A level set from which every solution tends to the origin.

    Attributes:
        level: The set is ``V(x) <= level``.
        certificate: The function and the proofs; the region of the rate is
            ``level - V >= 0``.
        excluded: The smallest level at which no proof was found; the best level
            for this function and this order lies between the two.

    References:
        [EQ-DYN-STAB-002], [REF-PAPACHRISTODOULOU-PRAJNA-2002].

    """

    level: Fraction
    certificate: LyapunovCertificate
    excluded: Fraction

    @_equation("EQ-DYN-STAB-002")
    def contains(self, state: Sequence[float]) -> bool:
        """Return whether a state lies in the region.

        References:
            [EQ-DYN-STAB-002]. The function is evaluated exactly.

        """
        value = self.certificate.function([Fraction(v) for v in state])
        return bool(value <= self.level)

    @_equation("EQ-DYN-STAB-002")
    def verify(self) -> bool:
        """Check the theorem in rational arithmetic.

        References:
            [EQ-DYN-STAB-002]. The set is that of the certificate.

        """
        wanted = self.level - self.certificate.function
        return self.certificate.region == (wanted,) and self.certificate.verify()


@_equation("EQ-DYN-STAB-002")
@_source("REF-PAPACHRISTODOULOU-PRAJNA-2002", where=None, relation="background")
def region_of_attraction(
    rhs: Field,
    dimension: int,
    *,
    function: Given | None = None,
    order: int | None = None,
    tolerance: float = 1e-3,
) -> AttractionRegion:
    """Return the largest level set for which convergence can be proved.

    Args:
        rhs: The field ``f(x)`` with ``f(0) = 0``.
        dimension: Number of states.
        function: A positive definite polynomial; by default the quadratic form
            that solves the Lyapunov equation of the linearization.
        order: Half of the degree of the proof; the smallest possible one by
            default. A higher order can enlarge the region.
        tolerance: Relative width of the final bracket of the level.

    Returns:
        The region with its proof.

    Raises:
        CertificateError: If no level could be proved.
        ValueError: If the linearization is not stable or the function does not
            fit.

    Equation:
        [EQ-DYN-STAB-002].

    References:
        [EQ-DYN-STAB-002], [REF-PAPACHRISTODOULOU-PRAJNA-2002].

    """
    n = dimension
    rates = _polynomials(rhs, n)
    v = _quadratic_form(rates) if function is None else as_polynomial(function, n)
    if min(map(sum, v.coefficients), default=0) < 2:
        raise ValueError("the function must start with quadratic terms")
    rate = _rate(v, rates)
    needed = max((rate.degree + 1) // 2, (v.degree + 1) // 2)
    half = needed if order is None else int(order)
    if half < needed:
        raise ValueError(f"order must be at least {needed}")

    @_equation("EQ-DYN-STAB-002")
    def attempt(level: Fraction) -> LyapunovCertificate | None:
        """Return the certificate for one level, or ``None``.

        References:
            [EQ-DYN-STAB-002]. The rate is negative where ``V <= c``.

        """
        try:
            return _proved(v, rates, (level - v,), half)
        except CertificateError:
            return None

    low, high = None, None
    best: LyapunovCertificate | None = None
    level = Fraction(1)
    for _ in range(60):
        found = attempt(level)
        if found is None:
            high = level
            level = level / 2 if low is None else (low + high) / 2
        else:
            low, best = level, found
            level = 2 * level if high is None else (low + high) / 2
        if low is not None and high is not None:
            if float(high - low) <= tolerance * float(low):
                break
        elif level > 2**40 or level < Fraction(1, 2**40):
            break
    if low is None or best is None:
        raise CertificateError("no level of the function could be proved")
    if high is None:
        raise CertificateError(
            "every level was proved; use find_lyapunov_function for a global proof"
        )
    return AttractionRegion(level=low, certificate=best, excluded=high)


@_equation("EQ-DYN-STAB-002")
def _quadratic_form(rates: Sequence[Polynomial]) -> Polynomial:
    """Return ``x'P x`` with ``A'P + P A = -I`` for the linearization ``A``.

    Raises:
        ValueError: If the linearization is not stable.

    References:
        [EQ-DYN-STAB-002]. The solution is rounded to rational numbers.

    """
    n = len(rates)
    units = [tuple(int(i == j) for j in range(n)) for i in range(n)]
    matrix = [
        [float(f.coefficients.get(unit, Fraction(0))) for unit in units] for f in rates
    ]
    turned = [list(row) for row in zip(*matrix, strict=True)]
    try:
        p = solve_continuous_lyapunov(
            turned, [[float(i == j) for j in range(n)] for i in range(n)]
        )
    except ValueError as error:
        raise ValueError("the linearization is not stable") from error
    top = max(abs(float(v)) for row in p for v in row)
    unit = Fraction(2) ** (round(math.log2(top)) - 20)
    table: dict[Index, Fraction] = {}
    for i in range(n):
        for j in range(n):
            key = tuple(a + b for a, b in zip(units[i], units[j], strict=True))
            table[key] = (
                table.get(key, Fraction(0)) + round(float(p[i][j]) / unit) * unit
            )
    form = Polynomial(n, table)
    if any(float(p[i][i]) <= 0.0 for i in range(n)):
        raise ValueError("the linearization is not stable")
    return form
