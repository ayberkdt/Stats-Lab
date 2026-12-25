"""Symmetries of differential equations and the Lie algebra that they form.

A vector field ``v`` is a symmetry of ``x' = f(x)`` if its flow maps solutions to
solutions. This holds exactly if ``[f, v] = 0``, and with a change of the time scale if
``[f, v] = c f`` with a number ``c`` ([EQ-SYM-FIELD-001]). For fields with polynomial
components of a degree these are linear equations for the coefficients, solved here with
fractions. Symmetries of degree one form a Lie algebra, and
:func:`~uncertis.numerics.lie.classify` tells which one. Changes of signs, with or
without a reversal of time, are found by linear algebra modulo two
([EQ-SYM-FIELD-002]).

Main entry points:
    ``symmetries``: all symmetries of a degree.
    ``SymmetryAlgebra``: the fields, their time scales and their Lie algebra.
    ``sign_symmetries``: changes of signs that keep or reverse the system.

Assumptions:
    The system has no noise.

Common pitfalls:
    - The system itself, ``v = f``, is always a symmetry. It is listed if its degree
      permits.
    - Fields of degree two or more need not form a finite algebra. Then ``algebra`` is
      ``None``.
    - Components are polynomials in all variables of the system. Those of the additional
      variables follow from those of the states and are not listed.

References:
    [EQ-SYM-FIELD-001], [EQ-SYM-FIELD-002], [REF-LEE-2012], [REF-MARSDEN-RATIU-1999].

"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.dynamics.symmetry._polynomials import combined, derived
from uncertis.dynamics.symmetry.systems import Definition, PolynomialSystem
from uncertis.numerics.lie import LieAlgebra
from uncertis.numerics.linalg._subspaces import Echelon, Sparse, null_space
from uncertis.numerics.optimize.polynomial import Polynomial, monomials

__all__ = ["SignSymmetry", "SymmetryAlgebra", "sign_symmetries", "symmetries"]

Index = tuple[int, ...]
Row = tuple[Polynomial, ...]

#: Largest number of unknown coefficients of one search.
_LARGEST = 4000


@dataclass(frozen=True, eq=False)
class SymmetryAlgebra:
    """The symmetries of a degree.

    Attributes:
        system: The system.
        degree: Largest degree of the components.
        fields: Components of every symmetry for the states.
        time_scales: The number ``c`` in ``[f, v] = c f`` for every symmetry: the flow
            of ``v`` over ``s`` changes times by the factor ``exp(c s)``.
        algebra: The Lie algebra with these basis vectors, or ``None`` if brackets leave
            their span.

    References:
        [EQ-SYM-FIELD-001].

    """

    system: PolynomialSystem = field(repr=False)
    degree: int
    fields: tuple[Row, ...]
    time_scales: tuple[Fraction, ...]
    algebra: LieAlgebra | None = field(repr=False)

    @_equation("EQ-SYM-FIELD-001")
    def __len__(self) -> int:
        """Return the number of independent symmetries.

        References:
            [EQ-SYM-FIELD-001]. No equation is evaluated.

        """
        return len(self.fields)

    @_equation("EQ-SYM-FIELD-001")
    def written(self) -> tuple[str, ...]:
        """Return the fields as text, for example ``x*d/dy - y*d/dx``.

        References:
            [EQ-SYM-FIELD-001]. No equation is evaluated.

        """
        found = []
        for row in self.fields:
            parts = []
            for name, component in zip(self.system.names, row, strict=False):
                if component.coefficients:
                    text = self.system.written(component)
                    single = len(component.coefficients) == 1
                    parts.append(f"{text if single else f'({text})'}*d/d{name}")
            text = " + ".join(parts).replace("+ -", "- ")
            found.append(text.replace("1*d/", "d/") if text.startswith("1*") else text)
        return tuple(found)


@_equation("EQ-SYM-FIELD-001")
@_source("REF-LEE-2012", where=None, relation="background")
@_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
def symmetries(
    system: PolynomialSystem, degree: int = 1, *, time_scaling: bool = True
) -> SymmetryAlgebra:
    """Return the symmetries whose components are polynomials of a degree.

    Args:
        system: A system without noise.
        degree: Largest degree of the components.
        time_scaling: Whether solutions may be run through faster or slower.

    Raises:
        ValueError: If the system has noise or there are too many unknowns.

    References:
        [EQ-SYM-FIELD-001], [REF-LEE-2012], [REF-MARSDEN-RATIU-1999].

    """
    integer_at_least(degree, "degree", minimum=0)
    if system.spread:
        raise ValueError("symmetries are searched for systems without noise")
    size, count = system.dimension, system.states
    chosen = [i for i in monomials(size, degree) if system.ideal.standard(i)]
    if len(chosen) * count > _LARGEST:
        raise ValueError(f"more than {_LARGEST} unknown coefficients")
    single = [Polynomial(size, {index: 1}) for index in chosen]
    rates = [system.generator(p) for p in single]
    ideal, drift = system.ideal, system.rates
    # The rate of change of a component minus the derivative of f along v.
    slopes = [
        [derived([row[j] for row in system.slopes], drift[i]) for j in range(count)]
        for i in range(count)
    ]
    rows: dict[tuple[int, Index], Sparse] = {}
    for j in range(count):
        for k, (monomial, rate) in enumerate(zip(single, rates, strict=True)):
            unknown = j * len(chosen) + k
            for i in range(count):
                value = -(slopes[i][j] * monomial)
                if i == j:
                    value = value + rate
                for index, number in ideal.normal(value).coefficients.items():
                    rows.setdefault((i, index), {})[unknown] = number
    unknowns = count * len(chosen)
    if time_scaling:
        for i in range(count):
            for index, number in drift[i].coefficients.items():
                rows.setdefault((i, index), {})[unknowns] = -number
    found = null_space(rows.values(), unknowns + 1)
    fields, scales, vectors = [], [], []
    for row in found:
        if not any(row[:unknowns]):
            continue
        fields.append(
            tuple(
                combined(row[j * len(chosen) : (j + 1) * len(chosen)], single, size)
                for j in range(count)
            )
        )
        scales.append(row[unknowns] if time_scaling else Fraction(0))
        vectors.append(row[:unknowns])
    algebra = _algebra(system, fields, vectors, chosen)
    return SymmetryAlgebra(system, degree, tuple(fields), tuple(scales), algebra)


@_equation("EQ-SYM-FIELD-001")
def _algebra(
    system: PolynomialSystem,
    fields: Sequence[Row],
    vectors: Sequence[Sequence[Fraction]],
    chosen: Sequence[Index],
) -> LieAlgebra | None:
    """Return the Lie algebra of fields, or ``None`` if a bracket leaves the span.

    References:
        [EQ-SYM-FIELD-001]. Brackets of fields, expanded in the fields.

    """
    if not fields:
        return None
    width, count = len(chosen), system.states
    places = {index: k for k, index in enumerate(chosen)}
    # Coordinates in the given vectors: every vector carries a marker of its own.
    form = Echelon(width * count + len(fields))
    for number, vector in enumerate(vectors):
        entries: Sparse = {i: v for i, v in enumerate(vector) if v}
        entries[width * count + number] = Fraction(1)
        form.add(entries)
    table: dict[tuple[int, int], Sparse] = {}
    lifted = [_through(system, row) for row in fields]
    for a in range(len(fields)):
        for b in range(a + 1, len(fields)):
            entries = {}
            for j in range(count):
                value = system.ideal.normal(
                    derived(lifted[a], fields[b][j]) - derived(lifted[b], fields[a][j])
                )
                for index, factor in value.coefficients.items():
                    if index not in places:
                        return None
                    entries[j * width + places[index]] = factor
            rest = form.reduced(entries)
            if any(i < width * count for i in rest):
                return None
            table[a, b] = {i - width * count: -v for i, v in rest.items()}
    return LieAlgebra(tuple(f"v{i + 1}" for i in range(len(fields))), table)


@_equation("EQ-SYM-LIFT-001")
def _through(system: PolynomialSystem, row: Row) -> list[Polynomial]:
    """Return a field on the states as a field on all variables.

    References:
        [EQ-SYM-LIFT-001]. The chain rule for the additional variables.

    """
    found = []
    for slopes in system.slopes:
        total = Polynomial(system.dimension, {})
        for slope, component in zip(slopes, row, strict=True):
            if slope.coefficients and component.coefficients:
                total = total + slope * component
        found.append(system.ideal.normal(total))
    return found


@dataclass(frozen=True, slots=True)
class SignSymmetry:
    """A change of signs of states that maps solutions to solutions.

    Attributes:
        signs: One sign per state.
        reverses_time: Whether solutions are run through backwards.

    References:
        [EQ-SYM-FIELD-002].

    """

    signs: tuple[int, ...]
    reverses_time: bool


@_equation("EQ-SYM-FIELD-002")
def sign_symmetries(system: PolynomialSystem) -> tuple[SignSymmetry, ...]:
    """Return independent changes of signs that keep or reverse a system.

    Every other one is a product of these. The additional variables change their signs
    with the states; a root of a sum of squares, for example, keeps it.

    Raises:
        ValueError: If the system has noise.

    References:
        [EQ-SYM-FIELD-002]. Linear equations modulo two for the exponents.

    """
    if system.spread:
        raise ValueError("symmetries are searched for systems without noise")
    size = system.dimension
    # Unknown bits: one per variable and one for the direction of time.
    rows = []
    for place, component in enumerate(system.rates[: system.states]):
        for index in component.coefficients:
            bits = sum(1 << i for i, k in enumerate(index) if k % 2)
            rows.append(bits ^ (1 << place) ^ (1 << size))
    for place, item in enumerate(system.definitions, system.states):
        rows.extend(_sign_rules(item, 1 << place))
    found = []
    for solution in _binary_null_space(rows, size + 1):
        signs = tuple(-1 if solution >> i & 1 else 1 for i in range(system.states))
        found.append(SignSymmetry(signs, bool(solution >> size & 1)))
    return tuple(found)


@_equation("EQ-SYM-FIELD-002")
def _sign_rules(item: Definition, own: int) -> list[int]:
    """Return the conditions that a function gets a sign when its argument gets one.

    References:
        [EQ-SYM-FIELD-002]. Odd functions pass the sign on, even ones drop it and all
        others need an argument that keeps its sign.

    """
    parities = [
        [
            sum(1 << i for i, k in enumerate(index) if k % 2)
            for index in part.coefficients
        ]
        for part in item.arguments
    ]
    first = parities[0]
    if item.kind in ("sin", "tanh", "atan", "asin") or (
        item.kind == "root" and item.degree % 2
    ):
        return [bits ^ own for bits in first]
    if item.kind in ("cos", "log"):
        return [own, *(bits ^ first[0] for bits in first)]
    if item.kind == "atan2":
        return [*(bits ^ own for bits in first), *parities[1]]
    return [own, *first]


@_equation("EQ-SYM-FIELD-002")
def _binary_null_space(rows: Sequence[int], size: int) -> list[int]:
    """Return a basis of all bit patterns with an even overlap with every row.

    References:
        [EQ-SYM-FIELD-002]. Elimination modulo two.

    """
    pivots: dict[int, int] = {}
    for given in rows:
        row = given
        for place, other in pivots.items():
            if row >> place & 1:
                row ^= other
        if row:
            place = row.bit_length() - 1
            for key, other in pivots.items():
                if other >> place & 1:
                    pivots[key] = other ^ row
            pivots[place] = row
    found = []
    for free in range(size):
        if free in pivots:
            continue
        solution = 1 << free
        for place, row in pivots.items():
            if row >> free & 1:
                solution |= 1 << place
        found.append(solution)
    return found
