"""Polynomials that separate a system from states that it must not reach.

If ``B' + k B <= 0`` holds along solutions for some number ``k``, a function ``B`` that
is not positive at the start never becomes positive. If it is positive where solutions
must not go, they do not get there. For polynomials these conditions are proved with
sums of squares in rational arithmetic. A noisy system can only be kept away with a
probability, and a similar function bounds it.

References:
    [REF-PRAJNA-JADBABAIE-PAPPAS-2007], [REF-PARRILO-2003].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least, positive_real
from uncertis.dynamics._certificates import centred, optimized, rate_of
from uncertis.numerics.linalg._subspaces import fraction_of
from uncertis.numerics.optimize.polynomial.algebra import Polynomial, monomials
from uncertis.numerics.optimize.polynomial.scaling import PolynomialUnits
from uncertis.numerics.optimize.polynomial.sums_of_squares import (
    CertificateError,
    Given,
    MomentProblem,
    NonnegativityCertificate,
    as_polynomial,
    certify_nonnegative,
)

__all__ = [
    "BarrierCertificate",
    "ReachProbabilityBound",
    "bound_reach_probability",
    "find_barrier",
]

Field = Callable[[Sequence[Any]], Sequence[Any]]


@dataclass(frozen=True)
class BarrierCertificate:
    """A proof that a system does not reach some states.

    Args:
        function: The function ``B`` of the state.
        rates: The right-hand side ``f`` of the system.
        start: Polynomials that are not negative where solutions start.
        unsafe: Polynomials that are not negative where solutions must not go.
        region: Polynomials that are not negative where the rate was examined. The proof
            holds as long as a solution stays there; without any it holds everywhere.
        decay: The number ``k``.
        below: The proof of ``B <= 0`` at the start.
        above: The proof of ``B >= m`` for a number ``m > 0`` at the unsafe states.
        falling: The proof of ``B' + k B <= 0`` in the region.
        border: Proofs that ``B`` is positive on the border of the region. With them no
            solution leaves the region, and the other proofs hold for all times.
        inside: Proofs that the start lies in the region.

    References:
        [EQ-DYN-BARRIER-001], [REF-PRAJNA-JADBABAIE-PAPPAS-2007]. No other equation is
        evaluated.

    """

    function: Polynomial
    rates: tuple[Polynomial, ...]
    start: tuple[Polynomial, ...]
    unsafe: tuple[Polynomial, ...]
    region: tuple[Polynomial, ...]
    decay: Fraction
    below: NonnegativityCertificate
    above: NonnegativityCertificate
    falling: NonnegativityCertificate
    border: tuple[NonnegativityCertificate, ...] = ()
    inside: tuple[NonnegativityCertificate, ...] = ()

    @_equation("EQ-DYN-BARRIER-001")
    def __call__(self, state: Sequence[float]) -> float:
        """Return the value of the function; it is not positive where solutions can be.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        return float(self.function(state))

    @_equation("EQ-DYN-BARRIER-001")
    def verify(self) -> bool:
        """Check all proofs from the given system, in rational arithmetic.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        rate = _watched(self.function, self.rates, self.decay)
        edges = _of_states(self.region, len(self.rates))
        kept = not self.border and not self.inside
        if self.border:
            kept = len(self.border) == len(self.inside) == len(edges) and all(
                _proves(proof, self.function, (), positive=True, border=(g,))
                and _proves(other, g, self.start)
                for proof, other, g in zip(self.border, self.inside, edges, strict=True)
            )
        return (
            kept
            and _proves(self.below, -self.function, self.start)
            and _proves(self.above, self.function, self.unsafe, positive=True)
            and _proves(self.falling, -rate, self.region)
        )

    @property
    @_equation("EQ-DYN-BARRIER-001")
    def holds_for_all_times(self) -> bool:
        """Return whether no solution can leave the region where the rate is known.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        return len(self.border) == len(_of_states(self.region, len(self.rates)))


@_equation("EQ-DYN-BARRIER-001")
@_equation("EQ-DYN-BARRIER-003")
@_source("REF-PRAJNA-JADBABAIE-PAPPAS-2007", where=None, relation="background")
def find_barrier(
    rhs: Field,
    dimension: int,
    *,
    start: Sequence[Given],
    unsafe: Sequence[Given],
    region: Sequence[Given] = (),
    unknowns: int = 0,
    degree: int = 4,
    order: int | None = None,
    decay: float | None = None,
    contained: bool = False,
) -> BarrierCertificate:
    """Search for a function that separates a system from unsafe states, and prove it.

    Args:
        rhs: ``f(x)``; with unknown inputs ``w`` a function of the states and then the
            inputs in one sequence. It returns one polynomial per state.
        dimension: Number of states.
        start: Polynomials that are not negative where solutions start.
        unsafe: Polynomials that are not negative where solutions must not go.
        region: Polynomials that are not negative where the system is examined,
            functions of the states and the unknown inputs. A proof for a bounded region
            is easier.
        unknowns: Number of unknown inputs. They may change at any time within the
            region.
        degree: Degree of the function.
        order: Half of the degree of the proofs; the smallest possible one by default.
        decay: The number ``k`` of the condition ``B' + k B <= 0``. By default several
            values of both signs are tried, which fit the fastest rate of the system.
        contained: Also prove that the region contains the start and that no solution
            leaves it.

    Returns:
        The function with its proofs.

    Raises:
        CertificateError: If no function of this degree was found. This does not mean
            that the unsafe states are reached.
        ValueError: If an argument is out of range.

    References:
        [EQ-DYN-BARRIER-001], [EQ-DYN-BARRIER-003], [REF-PRAJNA-JADBABAIE-PAPPAS-2007].
        No other equation is evaluated.

    """
    n = integer_at_least(dimension, "dimension")
    total = n + integer_at_least(unknowns, "unknowns", minimum=0)
    top = integer_at_least(degree, "degree")
    rates = _components(rhs, n, total)
    sets = _Sets.of(start, unsafe, region, n, total)
    units = _Units(rates, sets)
    terms = monomials(n, top)
    fields, areas = units.fields(rates), units.sets(sets)
    zero, one = Polynomial.constant(n, 0), Polynomial.constant(n, 1)
    edges = _of_states(sets.region, n) if contained else ()
    near = _of_states(areas.region, n) if contained else ()
    failure = CertificateError("no function of this degree was found")
    # At an equilibrium ``B'`` is zero, so ``k = 0`` leaves no room for a proof there.
    speed = Fraction(2) ** -units.clock
    tried = (
        (1, Fraction(1, 8), 8, -1, 0)
        if decay is None
        else (fraction_of(decay, "decay") / speed,)
    )
    for share in tried:
        rate = Fraction(share)
        # The unknown numbers are the coefficients and the height at the unsafe states,
        # which has to be positive too.
        parts = [
            [-p, p, -_watched(p, fields, rate), zero, *(p for _ in near)]
            for p in (Polynomial(n, {index: 1}) for index in terms)
        ]
        flat = Polynomial.constant(total, 0)
        parts.append([zero, -one, flat, one, *(-one for _ in near)])
        regions = (areas.start, areas.unsafe, areas.region, (), *(() for _ in near))
        borders = ((), (), (), (), *((g,) for g in near))
        try:
            values, _ = centred(parts, _problems(parts, regions, order, borders))
        except CertificateError as error:
            failure = error
            continue
        for digits in (12, 20, 30):
            numbers = _rounded(values, digits)
            function = units.restored(
                Polynomial(n, dict(zip(terms, numbers, strict=False)))
            )
            turned = _watched(function, rates, rate * speed)
            try:
                found = BarrierCertificate(
                    function,
                    rates,
                    sets.start,
                    sets.unsafe,
                    sets.region,
                    rate * speed,
                    below=_proof(-function, sets.start, order),
                    above=_proof(function, sets.unsafe, order, bound=numbers[-1] / 2),
                    falling=_proof(-turned, sets.region, order),
                    border=tuple(
                        _proof(function, (), order, bound=numbers[-1] / 2, border=(g,))
                        for g in edges
                    ),
                    inside=tuple(_proof(g, sets.start, order) for g in edges),
                )
            except CertificateError as error:
                failure = error
                continue
            if found.verify():
                return found
    raise failure


@dataclass(frozen=True)
class ReachProbabilityBound:
    """A proved bound of the probability that a noisy system reaches unsafe states.

    Args:
        probability: The bound, for every start in the given set.
        function: The function ``B``, at least one at the unsafe states.
        at_start: A bound of ``B`` at the start.
        growth: A bound of how fast the mean of ``B`` can grow.
        duration: Length of the time span.
        rates: The drift ``f`` of the system.
        spread: The matrix ``S S'`` of its noise.
        start: Polynomials that are not negative where paths start.
        unsafe: Polynomials that are not negative where paths must not go.
        region: Polynomials that are not negative where the system was examined.
        proofs: The proofs that ``B`` is bounded at the start, at least one at the
            unsafe states, never negative, and that its mean grows no faster than
            stated.

    References:
        [EQ-DYN-BARRIER-002], [REF-PRAJNA-JADBABAIE-PAPPAS-2007]. No other equation is
        evaluated.

    """

    probability: float
    function: Polynomial
    at_start: Fraction
    growth: Fraction
    duration: float
    rates: tuple[Polynomial, ...] = field(repr=False)
    spread: tuple[tuple[Polynomial, ...], ...] = field(repr=False)
    start: tuple[Polynomial, ...] = field(repr=False)
    unsafe: tuple[Polynomial, ...] = field(repr=False)
    region: tuple[Polynomial, ...] = field(repr=False)
    proofs: tuple[NonnegativityCertificate, ...] = field(repr=False)

    @_equation("EQ-DYN-BARRIER-002")
    def verify(self) -> bool:
        """Check all proofs from the given system, in rational arithmetic.

        References:
            [EQ-DYN-BARRIER-002]. No other equation is evaluated.

        """
        if len(self.proofs) != 4:
            return False
        below, above, positive, slow = self.proofs
        n = self.function.dimension
        turned = _mean_rate(self.function, self.rates, self.spread)
        whole = self.at_start + self.growth * Fraction(self.duration)
        level = Polynomial.constant(n, self.at_start)
        rise = Polynomial.constant(n, self.growth)
        return (
            _proves(below, level - self.function, self.start)
            and _proves(above, self.function, self.unsafe)
            and above.bound >= 1
            and _proves(positive, self.function, self.region)
            and _proves(slow, rise - turned, self.region)
            and self.growth >= 0
            and Fraction(self.probability) >= min(whole, Fraction(1))
        )


@_equation("EQ-DYN-BARRIER-002")
@_equation("EQ-DYN-BARRIER-003")
@_source("REF-PRAJNA-JADBABAIE-PAPPAS-2007", where=None, relation="background")
def bound_reach_probability(
    drift: Field,
    diffusion: Field,
    dimension: int,
    *,
    start: Sequence[Given],
    unsafe: Sequence[Given],
    duration: float,
    region: Sequence[Given] = (),
    degree: int = 4,
    order: int | None = None,
) -> ReachProbabilityBound:
    """Bound the probability that ``dx = f dt + S dW`` reaches unsafe states.

    A function ``B`` that is never negative and at least one at the unsafe states gives
    the bound ``B(x_0) + c T``, if its mean grows at most with the rate ``c``.

    Args:
        drift: ``f(x)``, one polynomial per state.
        diffusion: ``S(x)``, one row per state with one polynomial per source of noise.
        dimension: Number of states.
        start: Polynomials that are not negative where paths start.
        unsafe: Polynomials that are not negative where paths must not go.
        duration: Length ``T`` of the time span.
        region: Polynomials that are not negative where the system is examined. If a
            path can leave the region, the bound only covers the time before.
        degree: Degree of ``B``, an even number.
        order: Half of the degree of the proofs; the smallest possible one by default.

    Raises:
        CertificateError: If no function of this degree was found.
        ValueError: If an argument is out of range.

    References:
        [EQ-DYN-BARRIER-002], [EQ-DYN-BARRIER-003], [REF-PRAJNA-JADBABAIE-PAPPAS-2007].
        No other equation is evaluated.

    """
    n = integer_at_least(dimension, "dimension")
    top = integer_at_least(degree, "degree", minimum=2)
    span = Fraction(positive_real(duration, "duration"))
    rates = _components(drift, n, n)
    spread = _spread(diffusion, n)
    sets = _Sets.of(start, unsafe, region, n, n)
    units = _Units(rates, sets)
    problem = _Noisy(rates, spread, sets, units, span, order)
    best: ReachProbabilityBound | None = None
    failure = CertificateError("no function of this degree passed the check")
    # A function of a lower degree is allowed as well, and it may pass the check when
    # the numbers of the higher one are too close to the border.
    for highest in range(2, top + 1, 2):
        try:
            found = problem.bound(monomials(n, highest))
        except CertificateError as error:
            failure = error
            continue
        if best is None or found.probability < best.probability:
            best = found
    if best is None:
        raise failure
    return best


@dataclass(frozen=True)
class _Noisy:
    """A noisy system with its regions.

    References:
        [EQ-DYN-BARRIER-002]. No other equation is evaluated.

    """

    rates: tuple[Polynomial, ...]
    spread: list[list[Polynomial]]
    sets: _Sets
    units: _Units
    span: Fraction
    order: int | None

    @_equation("EQ-DYN-BARRIER-002")
    def bound(self, terms: Sequence[tuple[int, ...]]) -> ReachProbabilityBound:
        """Return the best bound with a function of the given monomials.

        References:
            [EQ-DYN-BARRIER-002]. No other equation is evaluated.

        """
        n, areas = len(self.rates), self.units.sets(self.sets)
        fields = self.units.fields(self.rates, clocked=False)
        spread = self.units.spread(self.spread)
        zero, one = Polynomial.constant(n, 0), Polynomial.constant(n, 1)
        # The unknown numbers are the coefficients, the bound at the start and the
        # growth during the time span.
        parts = [
            [-p, p, p, -_mean_rate(p, fields, spread) * self.span]
            for p in (Polynomial(n, {index: 1}) for index in terms)
        ]
        parts += [[one, zero, zero, zero], [zero, zero, zero, one]]
        fixed = [zero, -one, zero, zero]
        regions = (areas.start, areas.unsafe, areas.region, areas.region)
        # With the height at the unsafe states as one more unknown the conditions have
        # no constant part, and numbers in the middle of all solutions can be found.
        whole = [*([*row, zero] for row in parts), [*fixed, one]]
        middle, _ = centred(whole, _problems(whole, (*regions, ()), self.order))
        middle = [v / middle[-1] for v in middle[:-1]]
        best = optimized(
            parts,
            fixed,
            [*(0.0,) * len(terms), 1.0, 1.0],
            _problems([*parts, fixed], regions, self.order),
        )
        failure = CertificateError("no function of this degree passed the check")
        for share in (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.4, 1.0):
            # The best numbers lie on the border of all solutions. A step to the middle
            # makes all matrices regular.
            values = [
                (1.0 - share) * a + share * b for a, b in zip(best, middle, strict=True)
            ]
            try:
                return self._checked(terms, _rounded(values, 40, scale=False))
            except CertificateError as error:
                failure = error
        raise failure

    @_equation("EQ-DYN-BARRIER-002")
    def _checked(
        self, terms: Sequence[tuple[int, ...]], numbers: Sequence[Fraction]
    ) -> ReachProbabilityBound:
        """Return the bound for given numbers with its proofs.

        References:
            [EQ-DYN-BARRIER-002]. No other equation is evaluated.

        """
        n, sets = len(self.rates), self.sets
        function = self.units.restored(
            Polynomial(n, dict(zip(terms, numbers, strict=False)))
        )
        at_start, growth = numbers[-2], max(numbers[-1], Fraction(0)) / self.span
        level, rise = Polynomial.constant(n, at_start), Polynomial.constant(n, growth)
        turned = _mean_rate(function, self.rates, self.spread)
        proofs = (
            _proof(level - function, sets.start, self.order),
            _proof(function, sets.unsafe, self.order, bound=Fraction(1)),
            _proof(function, sets.region, self.order),
            _proof(rise - turned, sets.region, self.order),
        )
        limit = min(at_start + growth * self.span, Fraction(1))
        found = ReachProbabilityBound(
            math.nextafter(float(limit), math.inf) if limit < 1 else 1.0,
            function,
            at_start,
            growth,
            float(self.span),
            self.rates,
            tuple(map(tuple, self.spread)),
            sets.start,
            sets.unsafe,
            sets.region,
            proofs,
        )
        if not found.verify():
            raise CertificateError("the proof did not pass its check")
        return found


@dataclass(frozen=True)
class _Sets:
    """The three regions of a problem.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """

    start: tuple[Polynomial, ...]
    unsafe: tuple[Polynomial, ...]
    region: tuple[Polynomial, ...]

    @classmethod
    @_equation("EQ-DYN-BARRIER-001")
    def of(
        cls,
        start: Sequence[Given],
        unsafe: Sequence[Given],
        region: Sequence[Given],
        states: int,
        total: int,
    ) -> _Sets:
        """Record the polynomials.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        if not start or not unsafe:
            raise ValueError("start and unsafe need at least one polynomial each")
        return cls(
            tuple(as_polynomial(g, states) for g in start),
            tuple(as_polynomial(g, states) for g in unsafe),
            tuple(as_polynomial(g, total) for g in region),
        )


class _Units:
    """Sizes of the states and of the time as powers of two.

    The search is made without units; the proofs are for the polynomials of the user.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """

    @_equation("EQ-DYN-BARRIER-001")
    def __init__(self, rates: Sequence[Polynomial], sets: _Sets) -> None:
        """Find sizes for which the regions have the size one.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        n, total = len(rates), rates[0].dimension
        lifted = [_lifted(g, total) for g in (*sets.unsafe, *sets.start)]
        found = PolynomialUnits.of(
            lifted[0], [*lifted[1:], *sets.region], constant=True
        ).variables
        self.states = found[:n]
        self.whole = PolynomialUnits(found, 0, ())
        self.part = PolynomialUnits(self.states, 0, ())
        top = max(
            (
                abs(v)
                for f, s in zip(rates, self.states, strict=True)
                for v in self.whole.reduced(f, s).coefficients.values()
            ),
            default=Fraction(1),
        )
        self.clock = -round(math.log2(top)) if top else 0

    @_equation("EQ-DYN-BARRIER-001")
    def fields(
        self, rates: Sequence[Polynomial], *, clocked: bool = True
    ) -> list[Polynomial]:
        """Return the right-hand side for the divided states.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        shift = self.clock if clocked else 0
        return [
            self.whole.reduced(f, s - shift)
            for f, s in zip(rates, self.states, strict=True)
        ]

    @_equation("EQ-DYN-BARRIER-001")
    def spread(self, matrix: Sequence[Sequence[Polynomial]]) -> list[list[Polynomial]]:
        """Return the matrix of the noise for the divided states.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        return [
            [self.part.reduced(v, a + b) for v, b in zip(row, self.states, strict=True)]
            for row, a in zip(matrix, self.states, strict=True)
        ]

    @_equation("EQ-DYN-BARRIER-001")
    def sets(self, sets: _Sets) -> _Sets:
        """Return the regions for the divided states, each polynomial with the size one.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """

        @_equation("EQ-DYN-BARRIER-001")
        def plain(group: Sequence[Polynomial], units: PolynomialUnits) -> Any:
            """Return polynomials whose largest coefficient is near one.

            References:
                [EQ-DYN-BARRIER-001]. No other equation is evaluated.

            """
            found = []
            for g in group:
                q = units.reduced(g, 0)
                top = max(
                    (abs(v) for v in q.coefficients.values()), default=Fraction(1)
                )
                found.append(q / Fraction(2) ** round(math.log2(top)) if top else q)
            return tuple(found)

        return _Sets(
            plain(sets.start, self.part),
            plain(sets.unsafe, self.part),
            plain(sets.region, self.whole),
        )

    @_equation("EQ-DYN-BARRIER-001")
    def restored(self, function: Polynomial) -> Polynomial:
        """Return a function of the divided states as a function of the states.

        References:
            [EQ-DYN-BARRIER-001]. No other equation is evaluated.

        """
        return Polynomial(
            function.dimension,
            {
                index: v
                / Fraction(2)
                ** sum(k * s for k, s in zip(index, self.states, strict=True))
                for index, v in function.coefficients.items()
            },
        )


@_equation("EQ-DYN-BARRIER-001")
def _components(rhs: Field, count: int, dimension: int) -> tuple[Polynomial, ...]:
    """Return the components of a field as exact polynomials.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    return tuple(
        Polynomial.from_function(lambda x, i=i: rhs(x)[i], dimension)  # type: ignore[misc]
        for i in range(count)
    )


@_equation("EQ-DYN-BARRIER-001")
def _watched(
    function: Polynomial, rates: Sequence[Polynomial], decay: Fraction
) -> Polynomial:
    """Return ``B' + k B`` in all variables.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    whole = _lifted(function, rates[0].dimension)
    return rate_of(function, rates) + whole * decay


@_equation("EQ-DYN-BARRIER-002")
def _spread(diffusion: Field, n: int) -> list[list[Polynomial]]:
    """Return ``S S'`` as a matrix of polynomials.

    References:
        [EQ-DYN-BARRIER-002]. No other equation is evaluated.

    """
    names = [Polynomial.variable(n, i) for i in range(n)]
    rows = []
    for row in diffusion(names):
        entries = row if isinstance(row, Sequence) else (row,)
        rows.append(
            [
                v if isinstance(v, Polynomial) else Polynomial.constant(n, v)
                for v in entries
            ]
        )
    if len(rows) != n or len({len(row) for row in rows}) != 1:
        raise ValueError("diffusion needs one row per state, all of the same length")
    found = []
    for p in rows:
        line = []
        for q in rows:
            total = Polynomial(n, {})
            for a, b in zip(p, q, strict=True):
                total = total + a * b
            line.append(total)
        found.append(line)
    return found


@_equation("EQ-DYN-BARRIER-002")
def _mean_rate(
    function: Polynomial,
    rates: Sequence[Polynomial],
    spread: Sequence[Sequence[Polynomial]],
) -> Polynomial:
    """Return the rate at which the mean of a function changes along the paths.

    References:
        [EQ-DYN-BARRIER-002]. No other equation is evaluated.

    """
    total = rate_of(function, rates)
    for i, row in enumerate(spread):
        slope = function.derivative(i)
        for j, v in enumerate(row):
            total = total + slope.derivative(j) * v * Fraction(1, 2)
    return total


@_equation("EQ-DYN-BARRIER-001")
def _lifted(p: Polynomial, dimension: int) -> Polynomial:
    """Return a polynomial as one in more variables, which it does not contain.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    extra = (0,) * (dimension - p.dimension)
    return Polynomial(
        dimension, {index + extra: v for index, v in p.coefficients.items()}
    )


@_equation("EQ-DYN-BARRIER-001")
def _problems(
    parts: Sequence[Sequence[Polynomial]],
    regions: Sequence[Sequence[Polynomial]],
    order: int | None,
    borders: Sequence[Sequence[Polynomial]] | None = None,
) -> list[MomentProblem]:
    """Return the moments of every condition, with as few monomials as possible.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    found = []
    for k, region in enumerate(regions):
        n = parts[0][k].dimension
        border = borders[k] if borders else ()
        occurring = Polynomial(n, {a: 1 for row in parts for a in row[k].coefficients})
        half = _half([occurring, *region, *border], order)
        found.append(MomentProblem(n, region, border, half, occurring))
    return found


@_equation("EQ-DYN-BARRIER-001")
def _of_states(region: Sequence[Polynomial], count: int) -> tuple[Polynomial, ...]:
    """Return the polynomials that do not contain unknown inputs, for the states alone.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    return tuple(
        Polynomial(count, {index[:count]: v for index, v in g.coefficients.items()})
        for g in region
        if not any(any(index[count:]) for index in g.coefficients)
    )


@_equation("EQ-DYN-BARRIER-001")
def _half(polynomials: Sequence[Polynomial], order: int | None) -> int:
    """Return half of the degree of a proof.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    needed = max((p.degree + 1) // 2 for p in polynomials)
    return needed if order is None else max(int(order), needed)


@_equation("EQ-DYN-BARRIER-001")
def _proof(
    p: Polynomial,
    region: Sequence[Polynomial],
    order: int | None,
    *,
    bound: Fraction = Fraction(0),
    border: Sequence[Polynomial] = (),
) -> NonnegativityCertificate:
    """Return a proof that a polynomial is at least a number in a region or on a border.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    return certify_nonnegative(
        p,
        p.dimension,
        inequalities=region,
        equalities=border,
        bound=bound,
        order=_half([p, *region, *border], order),
    )


@_equation("EQ-DYN-BARRIER-001")
def _proves(
    proof: NonnegativityCertificate,
    polynomial: Polynomial,
    region: Sequence[Polynomial],
    *,
    positive: bool = False,
    border: Sequence[Polynomial] = (),
) -> bool:
    """Return whether a proof is right and is about the given polynomial and region.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    return (
        proof.verify()
        and proof.polynomial == polynomial
        and (proof.bound > 0 if positive else proof.bound >= 0)
        and set(proof.inequalities) <= set(region)
        and set(proof.equalities) == set(border)
    )


@_equation("EQ-DYN-BARRIER-001")
def _rounded(
    values: Sequence[float], digits: int, *, scale: bool = True
) -> list[Fraction]:
    """Return numbers with a few binary digits, divided by the largest one.

    References:
        [EQ-DYN-BARRIER-001]. No other equation is evaluated.

    """
    size = max(map(abs, values)) if scale else 1.0
    unit = Fraction(1, 2**digits)
    return [round(v / size / unit) * unit for v in values]
