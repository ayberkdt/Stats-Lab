"""Conserved quantities of differential equations, found and counted exactly.

A function is conserved if its rate of change is zero. Among the polynomials of a degree
these functions form the null space of a matrix of fractions, so they are found
completely: the answer "there is no other one up to this degree" is as exact as the
quantities themselves ([EQ-SYM-CON-001]). Products of quantities that are known already
are removed. How many of the rest are independent follows from the rank of their
derivatives ([EQ-SYM-CON-002]).

Populations and reactions conserve quantities with logarithms, such as
``d x - c log x + b y - a log y`` for predators and prey. They are found too, if a
variable or another given factor ``p`` divides its own rate of change.

Main entry points:
    ``conserved_quantities``: all of a degree, with their number.
    ``ConservedQuantity``: one of them, a function that can be evaluated.

Assumptions:
    The system has no noise.

Common pitfalls:
    - The search is complete for polynomials *of the degree* in the variables of the
      system. A conserved quantity can have a higher degree or be no polynomial.
    - Parameters are numbers here. Quantities that exist only for special values are
      found only at these values, and rounded parameters destroy them.

References:
    [EQ-SYM-CON-001], [EQ-SYM-CON-002], [REF-MARSDEN-RATIU-1999].

"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from random import Random
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.symmetry._polynomials import combined, derived
from uncertis.dynamics.symmetry.observables import generator_table
from uncertis.dynamics.symmetry.systems import PolynomialSystem
from uncertis.numerics import admath
from uncertis.numerics.linalg._subspaces import Echelon, Sparse, null_space
from uncertis.numerics.optimize.polynomial import Polynomial, monomials

__all__ = ["ConservedQuantities", "ConservedQuantity", "conserved_quantities"]

Index = tuple[int, ...]

#: A prime ``p = 2 q + 1`` with a prime ``q``: every square has one root of every small
#: degree that is a square.
_PRIME = 2305843009213691579


@dataclass(frozen=True)
class ConservedQuantity:
    """A function that keeps its value along every solution.

    Attributes:
        polynomial: The polynomial part.
        logarithms: Weights and arguments of logarithms ``log|p|`` that are added.
        text: The function as text.

    References:
        [EQ-SYM-CON-001].

    """

    polynomial: Polynomial
    logarithms: tuple[tuple[Fraction, Polynomial], ...]
    text: str
    _system: PolynomialSystem = field(repr=False, compare=False)

    @_equation("EQ-SYM-CON-001")
    def __call__(self, state: Sequence[Any]) -> Any:
        """Return the value at a state.

        References:
            [EQ-SYM-CON-001]. The function itself.

        """
        point = self._system.extended(state)
        if all(isinstance(v, (int, float)) for v in point):
            point = tuple(map(float, point))
        total = self.polynomial(point)
        for weight, argument in self.logarithms:
            total = total + float(weight) * admath.log(abs(argument(point)))
        return total


@dataclass(frozen=True, eq=False)
class ConservedQuantities:
    """All conserved quantities of a degree.

    Attributes:
        system: The system.
        degree: Largest degree of the polynomials.
        quantities: Quantities that generate all others by products and sums.
        dimension: Dimension of the space of conserved polynomials up to the degree,
            with the constants.
        independent: How many of the quantities are independent functions.

    References:
        [EQ-SYM-CON-001], [EQ-SYM-CON-002].

    """

    system: PolynomialSystem = field(repr=False)
    degree: int
    quantities: tuple[ConservedQuantity, ...]
    dimension: int
    independent: int

    @_equation("EQ-SYM-CON-001")
    def __len__(self) -> int:
        """Return the number of quantities.

        References:
            [EQ-SYM-CON-001]. No equation is evaluated.

        """
        return len(self.quantities)

    @_equation("EQ-SYM-CON-001")
    def written(self) -> tuple[str, ...]:
        """Return the quantities as text.

        References:
            [EQ-SYM-CON-001]. No equation is evaluated.

        """
        return tuple(q.text for q in self.quantities)


@_equation("EQ-SYM-CON-002")
@_equation("EQ-SYM-CON-001")
@_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
def conserved_quantities(
    system: PolynomialSystem,
    degree: int,
    *,
    factors: Sequence[Callable[[Sequence[Any]], Any] | Polynomial] = (),
) -> ConservedQuantities:
    """Return the conserved quantities up to a degree.

    A quantity with logarithms is listed only if it is independent of the others.

    Args:
        system: A system without noise.
        degree: Largest degree of the polynomials in all variables of the system.
        factors: Functions ``p`` whose logarithm may occur. Each must divide its own
            rate of change. Variables with this property are used without being named.

    Raises:
        ValueError: If the system has noise, a factor does not divide its rate of
            change, or there are too many monomials.

    References:
        [EQ-SYM-CON-001], [EQ-SYM-CON-002], [REF-MARSDEN-RATIU-1999].

    """
    integer_at_least(degree, "degree")
    if system.spread:
        raise ValueError(
            "conserved quantities are defined for systems without noise; "
            "closed_observables finds mean values that do not change"
        )
    chosen, images = generator_table(system, degree)
    divisors = _divisors(system, factors)
    size, extra = len(chosen), len(divisors)
    # The logarithms come first, so that they are the leading terms.
    rows: dict[Index, Sparse] = {}
    for place, rate in enumerate([*(k for _, k in divisors), *images]):
        for index, value in rate.coefficients.items():
            rows.setdefault(index, {})[place] = value
    found = null_space(rows.values(), size + extra)
    solved = [
        (
            tuple((row[k], divisors[k][0]) for k in range(extra) if row[k]),
            combined(
                row[extra:],
                [Polynomial(system.dimension, {index: 1}) for index in chosen],
                system.dimension,
            ),
        )
        for row in found
    ]
    plain = [p for logs, p in solved if not logs]
    generators = _generators(system, plain, degree, chosen)
    quantities = [
        ConservedQuantity(p, (), system.written(p), system) for p in generators
    ]
    independent = independent_functions(system, quantities)
    for logs, p in solved:
        if logs:
            words = [f"{w}*log|{system.written(q)}|" for w, q in logs]
            if p.coefficients:
                words.append(system.written(p))
            text = " + ".join(words).replace("+ -", "- ").replace("1*log", "log")
            item = ConservedQuantity(p, logs, text, system)
            rank = independent_functions(system, [*quantities, item])
            if rank > independent:
                quantities.append(item)
                independent = rank
    return ConservedQuantities(
        system, degree, tuple(quantities), len(plain), independent
    )


@_equation("EQ-SYM-CON-001")
def _divisors(
    system: PolynomialSystem,
    factors: Sequence[Callable[[Sequence[Any]], Any] | Polynomial],
) -> list[tuple[Polynomial, Polynomial]]:
    """Return polynomials ``p`` with their quotients ``L p / p``.

    Raises:
        ValueError: If a given factor does not divide its rate of change.

    References:
        [EQ-SYM-CON-001]. ``L log|p| = L p / p``.

    """
    size = system.dimension
    found = []
    for place in range(system.states):
        rate = system.rates[place]
        if rate.coefficients and all(index[place] for index in rate.coefficients):
            quotient = Polynomial(
                size,
                {
                    tuple(k - (i == place) for i, k in enumerate(index)): value
                    for index, value in rate.coefficients.items()
                },
            )
            found.append((Polynomial.variable(size, place), quotient))
    for item in factors:
        value = system.polynomial(item)
        if not value.degree:
            raise ValueError("a factor must not be constant")
        rate = system.generator(value)
        degree = max(rate.degree - value.degree, 0)
        quotient_ = _quotient(system, rate, value, degree)
        if quotient_ is None:
            raise ValueError(
                f"{system.written(value)} does not divide its rate of change"
            )
        if all(value != known for known, _ in found):
            found.append((value, quotient_))
    return [(p, k) for p, k in found if k.coefficients]


@_equation("EQ-SYM-CON-001")
def _quotient(
    system: PolynomialSystem, rate: Polynomial, value: Polynomial, degree: int
) -> Polynomial | None:
    """Return ``k`` with ``rate = k value`` up to the relations, or ``None``.

    References:
        [EQ-SYM-CON-001]. A linear system for the coefficients of ``k``.

    """
    size = system.dimension
    chosen = _monomials(system, degree)
    rows: dict[Index, Sparse] = {}
    for place, index in enumerate(chosen):
        product = system.ideal.normal(Polynomial(size, {index: 1}) * value)
        for column, number in product.coefficients.items():
            rows.setdefault(column, {})[place] = number
    count = len(chosen)
    for column, number in rate.coefficients.items():
        rows.setdefault(column, {})[count] = -number
    for vector in null_space(rows.values(), count + 1):
        if vector[count]:
            return Polynomial(
                size,
                {
                    index: vector[i] / vector[count]
                    for i, index in enumerate(chosen)
                    if vector[i]
                },
            )
    return None


@_equation("EQ-SYM-GEN-001")
def _monomials(system: PolynomialSystem, degree: int) -> list[Index]:
    """Return the independent monomials up to a degree.

    References:
        [EQ-SYM-GEN-001]. No equation is evaluated.

    """
    return [
        index
        for index in monomials(system.dimension, degree)
        if system.ideal.standard(index)
    ]


@_equation("EQ-SYM-CON-001")
def _generators(
    system: PolynomialSystem,
    space: Sequence[Polynomial],
    degree: int,
    chosen: Sequence[Index],
) -> list[Polynomial]:
    """Return elements of a space that are not products of simpler ones.

    References:
        [EQ-SYM-CON-001]. Products up to the degree are removed, low degrees first.

    """
    places = {index: i for i, index in enumerate(chosen)}
    known = Echelon(len(chosen))
    one = Polynomial.constant(system.dimension, 1)
    products = [one]
    known.add({places[(0,) * system.dimension]: Fraction(1)})
    found: list[Polynomial] = []
    ordered = sorted(space, key=lambda p: (p.degree, len(p.coefficients)))
    for value in ordered:
        row = {places[i]: v for i, v in value.coefficients.items()}
        if known.contains(row):
            continue
        found.append(value)
        # All products with powers of the new element.
        waiting = list(products)
        while waiting:
            new = []
            for item in waiting:
                product = system.ideal.normal(item * value)
                if item.degree + value.degree > degree or product.degree > degree:
                    continue
                products.append(product)
                new.append(product)
                known.add({places[i]: v for i, v in product.coefficients.items()})
            waiting = new
    return found


@_equation("EQ-SYM-CON-002")
def independent_functions(
    system: PolynomialSystem, quantities: Sequence[ConservedQuantity]
) -> int:
    """Return how many functions of the states are independent.

    The rank of the derivatives with respect to the states is computed at random points
    with whole numbers modulo a prime with 19 digits. It can be smaller than the
    true number only by an accident with a probability near ``1e-18``.

    References:
        [EQ-SYM-CON-002].

    """
    best = 0
    random = Random(1)
    for _ in range(3):
        point = _random_point(system, random)
        rows = []
        for item in quantities:
            row = [
                _modular(derived([s[j] for s in system.slopes], item.polynomial), point)
                for j in range(system.states)
            ]
            for weight, argument in item.logarithms:
                size = _modular(argument, point)
                scale = _reduced(weight) * pow(size, -1, _PRIME) if size else 0
                for j in range(system.states):
                    slope = derived([s[j] for s in system.slopes], argument)
                    row[j] = (row[j] + scale * _modular(slope, point)) % _PRIME
            rows.append(row)
        best = max(best, _modular_rank(rows))
    return best


@_equation("EQ-SYM-CON-002")
def _reduced(value: Fraction) -> int:
    """Return a fraction modulo the prime.

    References:
        [EQ-SYM-CON-002]. No other equation is evaluated.

    """
    return value.numerator * pow(value.denominator, -1, _PRIME) % _PRIME


@_equation("EQ-SYM-CON-002")
def _modular(value: Polynomial, point: Sequence[int]) -> int:
    """Return a polynomial at a point modulo the prime.

    References:
        [EQ-SYM-CON-002]. No other equation is evaluated.

    """
    total = 0
    for index, number in value.coefficients.items():
        term = _reduced(number)
        for v, k in zip(point, index, strict=True):
            if k:
                term = term * pow(v, k, _PRIME) % _PRIME
        total += term
    return total % _PRIME


@_equation("EQ-SYM-CON-002")
def _random_point(system: PolynomialSystem, random: Random) -> list[int]:
    """Return random values modulo the prime that satisfy all relations.

    References:
        [EQ-SYM-CON-002]. Roots exist for half of all points.

    """
    half = (_PRIME - 1) // 2
    while True:
        point = [random.randrange(1, _PRIME) for _ in range(system.dimension)]
        for place, item in enumerate(system.definitions, system.states):
            if item.kind == "root":
                value = _modular(item.arguments[0], point)
                if value == 0 or (item.degree > 1 and pow(value, half, _PRIME) != 1):
                    break
                exponent = pow(item.degree, -1, half) if item.degree > 1 else 1
                point[place] = pow(pow(value, exponent, _PRIME), -1, _PRIME)
            elif item.kind in ("sin", "cos"):
                partner = next(
                    k
                    for k, other in enumerate(system.definitions, system.states)
                    if other.arguments == item.arguments
                    and {other.kind, item.kind} == {"sin", "cos"}
                )
                if partner > place:
                    t = point[place]
                    below = pow(1 + t * t, -1, _PRIME)
                    pair = {
                        "sin": 2 * t * below % _PRIME,
                        "cos": (1 - t * t) * below % _PRIME,
                    }
                    point[place] = pair[item.kind]
                    point[partner] = pair["cos" if item.kind == "sin" else "sin"]
            elif item.kind == "exp":
                for k, other in enumerate(system.definitions, system.states):
                    if (
                        k < place
                        and other.kind == "exp"
                        and other.arguments[0] == -item.arguments[0]
                    ):
                        point[place] = pow(point[k], -1, _PRIME)
        else:
            return point


@_equation("EQ-SYM-CON-002")
def _modular_rank(rows: Sequence[Sequence[int]]) -> int:
    """Return the rank of a matrix modulo the prime.

    References:
        [EQ-SYM-CON-002]. Elimination.

    """
    table = [list(row) for row in rows]
    rank = 0
    columns = len(table[0]) if table else 0
    for column in range(columns):
        pivot = next((i for i in range(rank, len(table)) if table[i][column]), None)
        if pivot is None:
            continue
        table[rank], table[pivot] = table[pivot], table[rank]
        inverse = pow(table[rank][column], -1, _PRIME)
        for i in range(rank + 1, len(table)):
            factor = table[i][column] * inverse % _PRIME
            if factor:
                table[i] = [
                    (a - factor * b) % _PRIME
                    for a, b in zip(table[i], table[rank], strict=True)
                ]
        rank += 1
    return rank


__all__ += ["independent_functions"]
