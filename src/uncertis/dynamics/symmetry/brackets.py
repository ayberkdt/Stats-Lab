"""Poisson brackets, Hamiltonian systems and the algebra of their conserved quantities.

A bracket ``{p, q} = sum_ij d_i p B_ij d_j q`` with the identity of Jacobi turns an
energy ``H`` into the system ``x' = {x, H}`` ([EQ-SYM-POIS-001]). The bracket of two
conserved quantities is conserved again. On a level where the quantities that commute
with all others have fixed values, the rest often forms a Lie algebra of finite
dimension: the hidden symmetry of the problem. For the motion around one center it is
``so(4)`` for ellipses, ``se(3)`` for parabolas and ``so(3,1)`` for hyperbolas
([EQ-SYM-POIS-002]).

Main entry points:
    ``canonical_bracket``: positions and momenta.
    ``lie_poisson_bracket``: momenta of a Lie group, such as the angular momentum of a
        rigid body.
    ``poisson_bracket``: any matrix ``B(x)`` with polynomial entries.
    ``PoissonBracket.system``: the equations of motion for an energy.
    ``conserved_algebra``: the Lie algebra of conserved quantities.

Assumptions:
    The entries of ``B`` are polynomials of the states.

Common pitfalls:
    - Fix the values of commuting quantities with ``levels``. Without them the brackets
      are products such as ``H L`` and the span is not closed.

References:
    [EQ-SYM-POIS-001], [EQ-SYM-POIS-002], [REF-MARSDEN-RATIU-1999].

"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.symmetry._polynomials import derived, read_number
from uncertis.dynamics.symmetry.conserved import ConservedQuantities
from uncertis.dynamics.symmetry.systems import PolynomialSystem, polynomial_system
from uncertis.numerics import trace_program
from uncertis.numerics.lie import LieAlgebra
from uncertis.numerics.linalg._subspaces import Echelon, Sparse
from uncertis.numerics.optimize.polynomial import Polynomial

__all__ = [
    "PoissonBracket",
    "canonical_bracket",
    "conserved_algebra",
    "lie_poisson_bracket",
    "poisson_bracket",
]

Program = Callable[[Sequence[Any]], Any]
Index = tuple[int, ...]


@dataclass(frozen=True, eq=False)
class PoissonBracket:
    """A bracket of functions on the states.

    Args:
        names: Names of the states.
        matrix: The brackets of the states, polynomials of the states.

    Raises:
        ValueError: If the matrix is not antisymmetric or the identity of Jacobi fails.

    References:
        [EQ-SYM-POIS-001], [REF-MARSDEN-RATIU-1999].

    """

    names: tuple[str, ...]
    matrix: tuple[tuple[Polynomial, ...], ...] = field(repr=False)

    @_equation("EQ-SYM-POIS-001")
    def __post_init__(self) -> None:
        """Check both rules with fractions.

        References:
            [EQ-SYM-POIS-001]. The sum over the three cyclic orders is zero.

        """
        table, count = self.matrix, len(self.names)
        if len(table) != count or any(len(row) != count for row in table):
            raise ValueError("the bracket needs one row and column per state")
        for i in range(count):
            for j in range(i + 1):
                if table[i][j] != -table[j][i]:
                    raise ValueError(
                        f"the bracket of {self.names[i]} and {self.names[j]} is not "
                        "antisymmetric"
                    )
        for i, j, k in itertools.combinations(range(count), 3):
            total = Polynomial(count, {})
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                total = total + derived(table[a], table[b][c])
            if total.coefficients:
                raise ValueError(
                    "the identity of Jacobi fails for "
                    f"{self.names[i]}, {self.names[j]}, {self.names[k]}"
                )

    @_equation("EQ-SYM-POIS-001")
    @_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
    def system(
        self, energy: Program, *, extra: Sequence[Program] = ()
    ) -> PolynomialSystem:
        """Return the equations of motion ``x' = {x, H}``.

        Args:
            energy: The function ``H`` of the states.
            extra: Other functions whose variables are needed.

        References:
            [EQ-SYM-POIS-001], [REF-MARSDEN-RATIU-1999].

        """
        count = len(self.names)
        gradient = trace_program(energy, count).gradient()
        table = self.matrix

        @_equation("EQ-SYM-POIS-001")
        def rhs(state: Sequence[Any]) -> list[Any]:
            """Return ``sum_j B_ij d_j H``.

            References:
                [EQ-SYM-POIS-001]. The derivatives come from the recorded program.

            """
            slopes = gradient.evaluate(state, constant=read_number)
            found = []
            for row in table:
                total: Any = 0
                for entry, slope in zip(row, slopes, strict=True):
                    if entry.coefficients:
                        total = total + _value(entry, state) * slope
                found.append(total)
            return found

        return polynomial_system(rhs, self.names, extra=(energy, *extra))

    @_equation("EQ-SYM-POIS-001")
    def of(
        self, system: PolynomialSystem, first: Polynomial, second: Polynomial
    ) -> Polynomial:
        """Return the bracket of two polynomials in all variables of a system.

        References:
            [EQ-SYM-POIS-001]. The chain rule carries it to the additional variables.

        """
        count, size = len(self.names), system.dimension
        a = [derived([s[i] for s in system.slopes], first) for i in range(count)]
        b = [derived([s[i] for s in system.slopes], second) for i in range(count)]
        total = Polynomial(size, {})
        for i, row in enumerate(self.matrix):
            for j, entry in enumerate(row):
                if entry.coefficients and a[i].coefficients and b[j].coefficients:
                    total = total + a[i] * _widened(entry, size) * b[j]
        return system.ideal.normal(total)


@_equation("EQ-OPT-POLY-001")
def _value(entry: Polynomial, state: Sequence[Any]) -> Any:
    """Return a polynomial of recorded values without rounding its coefficients.

    References:
        [EQ-OPT-POLY-001]. The terms are added.

    """
    total: Any = 0
    for index, number in entry.coefficients.items():
        term: Any = number.numerator if number.denominator == 1 else number
        for v, k in zip(state, index, strict=True):
            if k:
                term = term * v**k
        total = total + term
    return total


@_equation("EQ-OPT-POLY-001")
def _widened(value: Polynomial, size: int) -> Polynomial:
    """Return a polynomial of the states as one of all variables.

    References:
        [EQ-OPT-POLY-001]. No equation is evaluated.

    """
    rest = (0,) * (size - value.dimension)
    return Polynomial(size, {(*k, *rest): v for k, v in value.coefficients.items()})


@_equation("EQ-SYM-POIS-001")
def canonical_bracket(
    positions: Sequence[str], momenta: Sequence[str]
) -> PoissonBracket:
    """Return the bracket with ``{q_i, p_i} = 1``.

    The states are all positions, then all momenta.

    Raises:
        ValueError: If the numbers of names differ.

    References:
        [EQ-SYM-POIS-001]. The constant matrix of Hamiltonian mechanics.

    """
    count = len(positions)
    if count != len(momenta) or not count:
        raise ValueError("there must be one momentum per position")
    size = 2 * count
    return PoissonBracket(
        (*positions, *momenta),
        tuple(
            tuple(
                Polynomial.constant(size, (j == i + count) - (i == j + count))
                for j in range(size)
            )
            for i in range(size)
        ),
    )


@_equation("EQ-SYM-POIS-001")
@_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
def lie_poisson_bracket(
    algebra: LieAlgebra, names: Sequence[str] = (), *, sign: int = 1
) -> PoissonBracket:
    """Return the bracket ``{m_i, m_j} = sum_k c_ij^k m_k`` of the momenta of a group.

    Args:
        algebra: The Lie algebra of the group.
        names: Names of the momenta; by default those of the basis vectors.
        sign: ``-1`` for momenta measured in the frame of the body.

    Raises:
        ValueError: If names or sign do not fit.

    References:
        [EQ-SYM-POIS-001], [REF-MARSDEN-RATIU-1999].

    """
    count = algebra.dimension
    titles = tuple(names) or algebra.names
    if len(titles) != count or sign not in (1, -1):
        raise ValueError("there must be one name per basis vector and a sign 1 or -1")
    unit = [tuple(int(i == k) for i in range(count)) for k in range(count)]
    return PoissonBracket(
        tuple(titles),
        tuple(
            tuple(
                Polynomial(
                    count,
                    {unit[k]: sign * algebra.constant(i, j, k) for k in range(count)},
                )
                for j in range(count)
            )
            for i in range(count)
        ),
    )


@_equation("EQ-SYM-POIS-001")
def poisson_bracket(matrix: Program, names: Sequence[str]) -> PoissonBracket:
    """Return the bracket with a matrix given as a function of the states.

    Raises:
        TypeError: If an entry is not a polynomial.
        ValueError: If the identity of Jacobi fails.

    References:
        [EQ-SYM-POIS-001]. The entries are read as polynomials.

    """
    count = len(names)
    rows = matrix(tuple(Polynomial.variable(count, i) for i in range(count)))
    zero = Polynomial(count, {})
    return PoissonBracket(
        tuple(names), tuple(tuple(zero + entry for entry in row) for row in rows)
    )


@_equation("EQ-SYM-POIS-002")
@_source("REF-MARSDEN-RATIU-1999", where=None, relation="background")
def conserved_algebra(
    bracket: PoissonBracket,
    quantities: ConservedQuantities,
    levels: Mapping[Program, Any] | None = None,
) -> LieAlgebra:
    """Return the Lie algebra of conserved quantities on a level.

    Args:
        bracket: The bracket of the system.
        quantities: The conserved quantities; those with logarithms are left out.
        levels: Values of quantities that commute with all others, for example of the
            energy.

    Returns:
        The algebra with basis vectors ``q1, q2, ...`` in the order of the quantities
        that are not fixed, and ``one`` for the constants if a bracket contains them.

    Raises:
        ValueError: If a bracket is not a combination of the quantities. Then fix the
            values of commuting quantities.

    References:
        [EQ-SYM-POIS-002], [REF-MARSDEN-RATIU-1999].

    """
    system = quantities.system
    fixed = {system.polynomial(f): value for f, value in (levels or {}).items()}
    if fixed:
        system = system.restricted(fixed)
    chosen: list[Polynomial] = []
    places: dict[Index, int] = {(0,) * system.dimension: 0}
    span = Echelon(0)
    rows: list[Sparse] = []
    for item in quantities.quantities:
        if item.logarithms:
            continue
        value = system.ideal.normal(item.polynomial)
        row = {
            places.setdefault(index, len(places)): number
            for index, number in value.coefficients.items()
        }
        trial = Echelon(0)
        for other in [{0: Fraction(1)}, *rows]:
            trial.add(other)
        if trial.contains(row):
            continue
        rows.append(row)
        chosen.append(value)
    count = len(chosen)
    # Every row carries a marker, so that coordinates can be read off.
    marked = [{0: Fraction(1)}, *rows]
    offset = 1_000_000_000
    for number, row in enumerate(marked):
        span.add({**row, offset + number: Fraction(1)})
    table: dict[tuple[int, int], Sparse] = {}
    constant = False
    for i in range(count):
        for j in range(i + 1, count):
            value = bracket.of(system, chosen[i], chosen[j])
            row = {}
            for index, factor in value.coefficients.items():
                if index not in places:
                    raise ValueError(_open_message(quantities, system, value))
                row[places[index]] = factor
            rest = span.reduced(row)
            if any(k < offset for k in rest):
                raise ValueError(_open_message(quantities, system, value))
            entries = {k - offset - 1: -v for k, v in rest.items()}
            if -1 in entries:
                constant = True
                entries[count] = entries.pop(-1)
            table[i, j] = entries
    names = [f"q{i + 1}" for i in range(count)] + (["one"] if constant else [])
    return LieAlgebra(tuple(names), table)


@_equation("EQ-SYM-POIS-002")
def _open_message(
    quantities: ConservedQuantities, system: PolynomialSystem, value: Polynomial
) -> str:
    """Return the text of the error for a bracket outside of the span.

    References:
        [EQ-SYM-POIS-002]. No equation is evaluated.

    """
    return (
        f"the bracket {system.written(value)} is not a combination of the "
        f"{len(quantities)} quantities; fix the values of those that commute with all"
    )
