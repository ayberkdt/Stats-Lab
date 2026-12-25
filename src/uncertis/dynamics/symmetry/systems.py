"""Differential equations as exact polynomials, with noise and with relations.

The generator ``L p = sum_i f_i d_i p + (1/2) sum_ij a_ij d_i d_j p`` gives the mean
rate of change of a function ``p`` along a system ([EQ-SYM-GEN-001]). If the right-hand
sides are polynomials, ``L`` maps polynomials to polynomials, and questions about the
system become linear algebra with fractions. Systems with roots, quotients,
exponentials, logarithms and trigonometric functions become polynomial with a few more
variables and exact relations between them ([EQ-SYM-LIFT-001]): the attraction
``-x / r^3`` is ``-x w^3`` with ``w^2 (x^2 + y^2 + z^2) = 1``.

Main entry points:
    ``polynomial_system``: the exact form of a differential equation written in Python.
    ``PolynomialSystem``: its generator, relations and additional variables.

Assumptions:
    The equations do not depend on time. Roots and quotients stay defined.

Common pitfalls:
    - A float is read as the decimal number that Python prints: ``0.1`` is one tenth.
      Pass ``Fraction(1, 3)`` for one third.
    - Numbers like ``admath.pi`` enter with sixteen digits. Statements then hold for
      this number and not for ``pi``.

References:
    [EQ-SYM-GEN-001], [EQ-SYM-LIFT-001], [REF-PAVLIOTIS-2014].

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.symmetry._lifting import Definition, helper_base, lifted
from uncertis.dynamics.symmetry._polynomials import (
    Ideal,
    combined,
    derived,
    read_number,
    written,
)
from uncertis.numerics.optimize.polynomial import Polynomial

__all__ = ["Definition", "PolynomialSystem", "polynomial_system"]

Program = Callable[[Sequence[Any]], Any]
Row = tuple[Polynomial, ...]


@dataclass(frozen=True, eq=False)
class PolynomialSystem:
    """A differential equation with polynomial coefficients.

    Attributes:
        names: Names of all variables: the states, then the additional variables.
        states: Number of states.
        rates: Mean rate of change of every variable.
        spread: Rate of the covariance of every pair of variables; empty without noise.
        definitions: What the additional variables stand for.
        ideal: The relations between the variables.
        slopes: Derivatives of every variable with respect to every state.

    References:
        [EQ-SYM-GEN-001], [EQ-SYM-LIFT-001].

    """

    names: tuple[str, ...]
    states: int
    rates: Row
    spread: tuple[Row, ...]
    definitions: tuple[Definition, ...]
    ideal: Ideal
    slopes: tuple[Row, ...]
    _programs: tuple[Program | None, ...] = field(repr=False)

    @property
    @_equation("EQ-SYM-GEN-001")
    def dimension(self) -> int:
        """Return the number of all variables.

        References:
            [EQ-SYM-GEN-001]. No equation is evaluated.

        """
        return len(self.names)

    @property
    @_equation("EQ-SYM-LIFT-001")
    def relations(self) -> tuple[str, ...]:
        """Return the relations between the variables as text.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        found = []
        for lead, rest in self.ideal.basis:
            left = Polynomial(self.dimension, {lead: Fraction(1)})
            right = Polynomial(self.dimension, rest)
            found.append(f"{self.written(left)} = {self.written(right)}")
        return tuple(found)

    @_equation("EQ-SYM-GEN-001")
    def written(self, value: Polynomial) -> str:
        """Return a polynomial as text with the names of this system.

        References:
            [EQ-SYM-GEN-001]. No equation is evaluated.

        """
        return written(value, self.names)

    @_equation("EQ-SYM-LIFT-001")
    def polynomial(self, value: Polynomial | Program | float | Fraction) -> Polynomial:
        """Return a function of the states as a polynomial of all variables.

        Args:
            value: A function of the sequence of states, a number, or a polynomial,
                which is reduced by the relations.

        Raises:
            ValueError: If the function needs variables that this system does not have.
                Name it in ``extra`` of :func:`polynomial_system`.

        References:
            [EQ-SYM-LIFT-001]. The function is read together with the system.

        """
        if isinstance(value, Polynomial):
            if value.dimension != self.dimension:
                raise ValueError("the polynomial has another number of variables")
            return self.ideal.normal(value)
        if not callable(value):
            return Polynomial.constant(self.dimension, read_number(value))
        given = value

        @_equation("EQ-SYM-LIFT-001")
        def single(state: Sequence[Any]) -> list[Any]:
            """Return the function as a list with one entry.

            References:
                [EQ-SYM-LIFT-001]. No equation is evaluated.

            """
            return [given(state)]

        found = lifted((*self._programs, single), self.names[: self.states])
        if [d.text for d in found.definitions] != [d.text for d in self.definitions]:
            known = {d.text for d in self.definitions}
            new = [d.text for d in found.definitions if d.text not in known]
            raise ValueError(
                f"the function needs other variables ({'; '.join(new)}); "
                "pass it as extra to polynomial_system"
            )
        return self.ideal.normal(found.outputs[-1][0])

    @_equation("EQ-SYM-GEN-001")
    @_source("REF-PAVLIOTIS-2014", where=None, relation="background")
    def generator(self, value: Polynomial) -> Polynomial:
        """Return the mean rate of change of a polynomial.

        References:
            [EQ-SYM-GEN-001], [REF-PAVLIOTIS-2014].

        """
        total = derived(self.rates, value)
        for i, row in enumerate(self.spread):
            first = value.derivative(i)
            if not first.coefficients:
                continue
            for j, entry in enumerate(row):
                if entry.coefficients:
                    second = first.derivative(j)
                    if second.coefficients:
                        total = total + entry * second * Fraction(1, 2)
        return self.ideal.normal(total)

    @_equation("EQ-SYM-LIFT-001")
    def extended(self, state: Sequence[Any]) -> tuple[Any, ...]:
        """Return the values of all variables at a state.

        Raises:
            ValueError: If the state has another length.

        References:
            [EQ-SYM-LIFT-001]. The definitions are evaluated in order.

        """
        if len(state) != self.states:
            raise ValueError(f"the state must have {self.states} entries")
        size = self.dimension
        values = [*state, *[0.0] * (size - self.states)]
        for place, item in enumerate(self.definitions, self.states):
            values[place] = item.value(values)
        return tuple(values)

    @_equation("EQ-SYM-GEN-001")
    def restricted(self, levels: Mapping[Polynomial, Any]) -> PolynomialSystem:
        """Return the system on the set where conserved quantities have given values.

        Args:
            levels: Values of polynomials whose rate of change is zero.

        Raises:
            ValueError: If a polynomial is not conserved or the values contradict the
                relations.

        References:
            [EQ-SYM-GEN-001]. The equations ``p = value`` are new relations.

        """
        found = [
            Polynomial(self.dimension, {lead: 1, **{k: -v for k, v in rest.items()}})
            for lead, rest in self.ideal.basis
        ]
        for value, level in levels.items():
            if self.generator(value).coefficients:
                raise ValueError(f"{self.written(value)} is not conserved")
            found.append(value - read_number(level))
        ideal = Ideal(self.dimension, found)
        return PolynomialSystem(
            self.names,
            self.states,
            tuple(ideal.normal(p) for p in self.rates),
            tuple(tuple(ideal.normal(p) for p in row) for row in self.spread),
            self.definitions,
            ideal,
            self.slopes,
            self._programs,
        )


@_equation("EQ-SYM-GEN-001")
@_equation("EQ-SYM-LIFT-001")
@_source("REF-PAVLIOTIS-2014", where=None, relation="background")
def polynomial_system(
    rhs: Program,
    names: Sequence[str] | int,
    *,
    noise: Program | None = None,
    covariance_rate: Program | None = None,
    extra: Sequence[Program] = (),
) -> PolynomialSystem:
    """Return the exact polynomial form of ``dx = f(x) dt + s(x) dW``.

    Args:
        rhs: The function ``f``, written with the arithmetic operators and
            :class:`~uncertis.numerics.admath`; it returns one entry per state.
        names: Names of the states, or their number for ``x1, x2, ...``.
        noise: The matrix ``s``, one row per state and one column per independent
            Wiener process, in the sense of Ito.
        covariance_rate: Instead of ``noise``: the matrix ``a = s s'``. It can be
            polynomial where ``s`` is not.
        extra: Functions of the state that will be used with the system. Their variables
            become part of it.

    Raises:
        TypeError: If a function has no exact polynomial form.
        ValueError: If shapes or names do not fit.

    References:
        [EQ-SYM-GEN-001], [EQ-SYM-LIFT-001], [REF-PAVLIOTIS-2014].

    """
    titles = _names(names)
    count = len(titles)
    if noise is not None and covariance_rate is not None:
        raise ValueError("give noise or covariance_rate, not both")

    @_equation("EQ-SYM-LIFT-001")
    def others(state: Sequence[Any]) -> list[Any]:
        """Return the additional functions.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        return [function(state) for function in extra]

    programs = (rhs, noise or covariance_rate, others if extra else None)
    form = lifted(programs, titles)
    drift, matrix, _ = form.outputs
    if len(drift) != count:
        raise ValueError(f"the right-hand side must have {count} entries")
    size = len(form.names)
    slopes = _slopes(count, size, form.definitions)
    ideal = Ideal(size, _relations(count, size, form.definitions))
    slopes = tuple(tuple(ideal.normal(p) for p in row) for row in slopes)
    rate = _rate(matrix, count, size, square=covariance_rate is not None)

    field_: list[Polynomial] = []
    for row in slopes:
        total = combined((), (), size)
        for i, part in enumerate(row):
            if part.coefficients:
                total = total + drift[i] * part
                for j, entry in enumerate(rate[i] if rate else ()):
                    if entry.coefficients:
                        total = total + entry * _total(part, slopes, j) * Fraction(1, 2)
        field_.append(ideal.normal(total))
    spread: tuple[Row, ...] = ()
    if rate:
        spread = tuple(
            tuple(ideal.normal(_paired(first, rate, second, size)) for second in slopes)
            for first in slopes
        )
    return PolynomialSystem(
        form.names,
        count,
        tuple(field_),
        spread,
        form.definitions,
        ideal,
        slopes,
        programs,
    )


@_equation("EQ-SYM-GEN-001")
def _names(names: Sequence[str] | int) -> tuple[str, ...]:
    """Return checked names of the states.

    Raises:
        ValueError: If there is none or a name occurs twice.

    References:
        [EQ-SYM-GEN-001]. No equation is evaluated.

    """
    if isinstance(names, int):
        names = [f"x{i + 1}" for i in range(names)]
    titles = tuple(str(name) for name in names)
    if not titles or len(set(titles)) != len(titles) or not all(titles):
        raise ValueError("the states need different names")
    return titles


@_equation("EQ-SYM-GEN-001")
def _rate(
    matrix: Sequence[Polynomial], count: int, size: int, *, square: bool
) -> tuple[Row, ...]:
    """Return the matrix ``a`` of the states from the entries that were given.

    Raises:
        ValueError: If the shape does not fit or ``a`` is not symmetric.

    References:
        [EQ-SYM-GEN-001]. ``a = s s'``.

    """
    if not matrix:
        return ()
    if len(matrix) % count:
        raise ValueError(f"the noise must have {count} rows of equal length")
    columns = len(matrix) // count
    rows = [tuple(matrix[i * columns : (i + 1) * columns]) for i in range(count)]
    if square:
        if columns != count:
            raise ValueError("covariance_rate must be a square matrix")
        for i in range(count):
            for j in range(i):
                if rows[i][j] != rows[j][i]:
                    raise ValueError("covariance_rate must be symmetric")
        return tuple(rows)
    zero = Polynomial(size, {})
    return tuple(
        tuple(
            sum((a * b for a, b in zip(first, second, strict=True)), zero)
            for second in rows
        )
        for first in rows
    )


@_equation("EQ-SYM-LIFT-001")
def _total(value: Polynomial, slopes: Sequence[Row], state: int) -> Polynomial:
    """Return the derivative with respect to a state, through all variables.

    References:
        [EQ-SYM-LIFT-001]. The chain rule.

    """
    return derived([row[state] for row in slopes], value)


@_equation("EQ-SYM-GEN-001")
def _paired(first: Row, rate: Sequence[Row], second: Row, size: int) -> Polynomial:
    """Return ``sum_ij g_i a_ij h_j``.

    References:
        [EQ-SYM-GEN-001]. The covariance rate of two variables.

    """
    total = Polynomial(size, {})
    for g, row in zip(first, rate, strict=True):
        if g.coefficients:
            for h, entry in zip(second, row, strict=True):
                if h.coefficients and entry.coefficients:
                    total = total + g * entry * h
    return total


@_equation("EQ-SYM-LIFT-001")
def _slopes(
    count: int, size: int, definitions: Sequence[Definition]
) -> tuple[Row, ...]:
    """Return the derivatives of all variables with respect to the states.

    References:
        [EQ-SYM-LIFT-001]. The rules of the derivatives.

    """
    zero, one = Polynomial(size, {}), Polynomial.constant(size, 1)
    rows: list[Row] = [
        tuple(one if i == j else zero for j in range(count)) for i in range(count)
    ]
    rows.extend((zero,) * count for _ in definitions)
    for place, item in enumerate(definitions, count):
        own = Polynomial.variable(size, place)
        inner = [
            [_total(part, rows, j) for j in range(count)] for part in item.arguments
        ]
        if item.kind == "root":
            outer = own ** (item.degree + 1) * Fraction(-1, item.degree)
        elif item.kind == "exp":
            outer = own
        elif item.kind == "tanh":
            outer = one - own * own
        elif item.kind in ("sin", "cos"):
            other = _partner(definitions, item, count, size)
            outer = other if item.kind == "sin" else -other
        else:
            outer = _helper(definitions, item, count, size)
            if item.kind == "acos":
                outer = -outer
        if item.kind == "atan2":
            y, x = item.arguments
            rows[place] = tuple(
                outer * (x * a - y * b) for a, b in zip(*inner, strict=True)
            )
        else:
            rows[place] = tuple(outer * a for a in inner[0])
    return tuple(rows)


@_equation("EQ-SYM-LIFT-001")
def _partner(
    definitions: Sequence[Definition], item: Definition, count: int, size: int
) -> Polynomial:
    """Return the cosine that belongs to a sine, or the other way round.

    References:
        [EQ-SYM-LIFT-001]. No equation is evaluated.

    """
    wanted = "cos" if item.kind == "sin" else "sin"
    place = next(
        k
        for k, d in enumerate(definitions)
        if d.kind == wanted and d.arguments == item.arguments
    )
    return Polynomial.variable(size, count + place)


@_equation("EQ-SYM-LIFT-001")
def _helper(
    definitions: Sequence[Definition], item: Definition, count: int, size: int
) -> Polynomial:
    """Return the root that occurs in the derivative of a function.

    References:
        [EQ-SYM-LIFT-001]. The rules of the derivatives.

    """
    parts = tuple(
        {
            tuple((i, k) for i, k in enumerate(index) if k): value
            for index, value in part.coefficients.items()
        }
        for part in item.arguments
    )
    base = helper_base(item.kind, parts)
    assert base is not None
    wanted = {tuple(sorted(key)): value for key, value in base[0].items()}
    for k, d in enumerate(definitions):
        if d.kind == "root":
            terms = {
                tuple((i, n) for i, n in enumerate(index) if n): value
                for index, value in d.arguments[0].coefficients.items()
            }
            if terms == wanted:
                own = Polynomial.variable(size, count + k)
                return own ** (d.degree // base[1])
    raise AssertionError("the root of a derivative is missing")


@_equation("EQ-SYM-LIFT-001")
def _relations(
    count: int, size: int, definitions: Sequence[Definition]
) -> list[Polynomial]:
    """Return the algebraic relations between the variables.

    References:
        [EQ-SYM-LIFT-001]. ``w^b g = 1``, ``s^2 + c^2 = 1`` and ``e(u) e(-u) = 1``.

    """
    found = []
    for place, item in enumerate(definitions, count):
        own = Polynomial.variable(size, place)
        if item.kind == "root":
            found.append(own**item.degree * item.arguments[0] - 1)
        elif item.kind == "sin":
            other = _partner(definitions, item, count, size)
            found.append(own * own + other * other - 1)
        elif item.kind == "exp":
            for k, other_item in enumerate(definitions, count):
                if (
                    k > place
                    and other_item.kind == "exp"
                    and other_item.arguments[0] == -item.arguments[0]
                ):
                    found.append(own * Polynomial.variable(size, k) - 1)
    return found
