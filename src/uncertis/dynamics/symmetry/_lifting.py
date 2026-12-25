"""Exact polynomial forms of programs with elementary functions.

``1 / r^3``, ``sin(theta)`` or ``exp(-h / H)`` are not polynomials. With new variables
for them the equations become polynomials again, because the derivatives of these
functions are polynomials in the functions themselves ([EQ-SYM-LIFT-001]). This module
reads a recorded program on numbers that carry such polynomials and collects the
variables that are needed.

Main entry points:
    ``lifted``: the outputs of a program as polynomials, with the new variables.
    ``Definition``: what a new variable stands for.

Assumptions:
    The program is evaluated where all its roots and quotients are defined.

Common pitfalls:
    - ``sin(a + b)`` is expanded, so that one pair of variables is used for every
      angle. A multiple of an angle beyond 12 is refused.

References:
    [EQ-SYM-LIFT-001], [REF-GRIEWANK-WALTHER-2008].

"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.dynamics.symmetry._polynomials import read_number, written
from uncertis.numerics import Program, admath, trace_program
from uncertis.numerics.autodiff.forward import _TapeOperand
from uncertis.numerics.optimize.polynomial import Polynomial

__all__ = ["Definition", "Lifting", "helper_base", "lifted"]

#: A monomial: pairs of a variable and its exponent, sorted by the variable.
Key = tuple[tuple[int, int], ...]
Sum = dict[Key, Fraction]
Frozen = tuple[tuple[Key, Fraction], ...]

#: Largest multiple of an angle or of an exponent that is expanded.
_MULTIPLE = 12

#: Letters for the names of the new variables.
_LETTERS = {
    "root": "w",
    "exp": "e",
    "sin": "s",
    "cos": "c",
    "log": "l",
    "tanh": "t",
    "atan": "a",
    "asin": "a",
    "acos": "a",
    "atan2": "a",
}


@dataclass(frozen=True)
class Definition:
    """What an additional variable stands for.

    Attributes:
        name: The name of the variable.
        kind: ``"root"``, ``"exp"``, ``"sin"``, ``"cos"``, ``"log"``, ``"tanh"``,
            ``"atan"``, ``"asin"``, ``"acos"`` or ``"atan2"``.
        arguments: The argument as a polynomial of the variables before this one; two
            for ``"atan2"``.
        degree: For ``"root"``: the variable is the argument to the power ``-1/degree``.
        text: The definition as text.

    References:
        [EQ-SYM-LIFT-001].

    """

    name: str
    kind: str
    arguments: tuple[Polynomial, ...]
    degree: int
    text: str

    @_equation("EQ-SYM-LIFT-001")
    def value(self, point: Sequence[Any]) -> Any:
        """Return the value of the variable at given values of the others.

        References:
            [EQ-SYM-LIFT-001]. The function itself is evaluated.

        """
        first = self.arguments[0](point)
        if isinstance(first, Fraction):
            first = float(first)
        if self.kind == "root":
            if self.degree == 1:
                return 1.0 / first
            root = (
                admath.sqrt(first) if self.degree == 2 else first ** (1.0 / self.degree)
            )
            return 1.0 / root
        if self.kind == "log":
            return admath.log(abs(first))
        if self.kind == "atan2":
            return admath.atan2(first, self.arguments[1](point))
        return getattr(admath, self.kind)(first)


@dataclass(frozen=True)
class Lifting:
    """Programs as polynomials of the states and of additional variables.

    Attributes:
        names: Names of all variables, the states first.
        outputs: The polynomials, one tuple for every program.
        definitions: The additional variables in order.

    References:
        [EQ-SYM-LIFT-001].

    """

    names: tuple[str, ...]
    outputs: tuple[tuple[Polynomial, ...], ...]
    definitions: tuple[Definition, ...]


@_equation("EQ-SYM-LIFT-001")
def lifted(
    programs: Sequence[Callable[[Sequence[Any]], Any] | None], names: Sequence[str]
) -> Lifting:
    """Return programs as polynomials with the variables that they need.

    Args:
        programs: Functions of the state that return sequences, or ``None``.
        names: Names of the states.

    Raises:
        TypeError: If a function has no exact polynomial form.
        ValueError: If a multiple of an angle or of an exponent is too large.

    References:
        [EQ-SYM-LIFT-001]. The recorded operations are run on polynomials.

    """
    count = len(names)
    recorded: list[Program | None] = []
    for program in programs:
        if program is None:
            recorded.append(None)
            continue
        recorded.append(trace_program(_flattened(program), count))
    needs: dict[tuple[str, Any], Any] = {}
    while True:
        book = _Book(count, needs)
        inputs = [_Lifted(book, {((i, 1),): Fraction(1)}) for i in range(count)]
        try:
            values: list[tuple[Sum, ...]] = []
            for item in recorded:
                if item is None:
                    values.append(())
                    continue
                found = item.evaluate(inputs, constant=_constant)
                values.append(tuple(book.terms(v) for v in found))
            break
        except _RepeatError:
            continue
    return book.finished(values, names)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _flattened(
    program: Callable[[Sequence[Any]], Any],
) -> Callable[[Sequence[Any]], list[Any]]:
    """Return a program whose result is one flat list.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

    """

    @_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
    def flat(state: Sequence[Any]) -> list[Any]:
        """Return the entries of the result, row after row.

        References:
            [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

        """
        found: list[Any] = []
        for row in program(state):
            found.extend(row if isinstance(row, Sequence) else (row,))
        return found

    return flat


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _constant(value: Any) -> Fraction:
    """Return a constant of the program as a fraction.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

    """
    return read_number(value)


class _RepeatError(Exception):
    """A variable must be defined more finely; the evaluation starts again."""


@_equation("EQ-OPT-POLY-001")
def _plus(a: Sum, b: Sum, factor: Fraction = Fraction(1)) -> Sum:
    """Return ``a + factor * b``.

    References:
        [EQ-OPT-POLY-001]. The coefficients are added.

    """
    table = dict(a)
    for key, value in b.items():
        new = table.get(key, Fraction(0)) + factor * value
        if new:
            table[key] = new
        else:
            table.pop(key, None)
    return table


@_equation("EQ-OPT-POLY-001")
def _times(a: Sum, b: Sum) -> Sum:
    """Return the product of two sums of monomials.

    References:
        [EQ-OPT-POLY-001]. The exponents are added.

    """
    table: Sum = {}
    for left, x in a.items():
        for right, y in b.items():
            joint = dict(left)
            for place, k in right:
                joint[place] = joint.get(place, 0) + k
            key = tuple(sorted(joint.items()))
            new = table.get(key, Fraction(0)) + x * y
            if new:
                table[key] = new
            else:
                table.pop(key, None)
    return table


@_equation("EQ-OPT-POLY-001")
def _to_power(base: Sum, exponent: int) -> Sum:
    """Return a power with a whole exponent that is not negative.

    References:
        [EQ-OPT-POLY-001]. Repeated squares.

    """
    result: Sum = {(): Fraction(1)}
    while exponent:
        if exponent & 1:
            result = _times(result, base)
        exponent >>= 1
        if exponent:
            base = _times(base, base)
    return result


@_equation("EQ-OPT-POLY-001")
def _frozen(terms: Sum) -> Frozen:
    """Return a sum of monomials as a key for tables.

    References:
        [EQ-OPT-POLY-001]. No equation is evaluated.

    """
    return tuple(sorted(terms.items()))


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _common_part(a: Fraction, b: Fraction) -> Fraction:
    """Return the largest number that divides both numbers a whole number of times.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

    """
    return Fraction(
        math.gcd(a.numerator * b.denominator, b.numerator * a.denominator),
        a.denominator * b.denominator,
    )


class _Book:
    """The additional variables of one evaluation.

    References:
        [EQ-SYM-LIFT-001].

    """

    @_equation("EQ-SYM-LIFT-001")
    def __init__(self, count: int, needs: dict[tuple[str, Any], Any]) -> None:
        """Start without additional variables.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        self.count = count
        self.needs = needs
        self.items: list[tuple[str, tuple[Frozen, ...], int]] = []
        self.known: dict[tuple[str, tuple[Frozen, ...], int], int] = {}

    @_equation("EQ-SYM-LIFT-001")
    def variable(self, kind: str, arguments: tuple[Frozen, ...], degree: int) -> int:
        """Return the place of a variable, new or known.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        key = (kind, arguments, degree)
        if key not in self.known:
            self.known[key] = self.count + len(self.items)
            self.items.append(key)
        return self.known[key]

    @_equation("EQ-SYM-LIFT-001")
    def root(self, base: Frozen, degree: int) -> tuple[int, int]:
        """Return the variable ``g^(-1/b)`` and ``b``, a multiple of a degree.

        References:
            [EQ-SYM-LIFT-001]. The roots of one argument share a variable.

        """
        key = ("root", base)
        b = self.needs.setdefault(key, degree)
        if b % degree:
            self.needs[key] = math.lcm(b, degree)
            raise _RepeatError
        return self.variable("root", (base,), b), b

    @_equation("EQ-SYM-LIFT-001")
    def power(self, base: Sum, exponent: Fraction) -> Sum:
        """Return a rational power of a sum as a sum.

        References:
            [EQ-SYM-LIFT-001]. ``g^(p/b) = g^k w^(k b - p)``.

        """
        if exponent >= 0 and exponent.denominator == 1:
            return _to_power(base, exponent.numerator)
        place, b = self.root(_frozen(base), exponent.denominator)
        whole = max(0, math.ceil(exponent))
        rest = (whole - exponent) * b
        return _times(_to_power(base, whole), {((place, rest.numerator),): Fraction(1)})

    @_equation("EQ-SYM-LIFT-001")
    def multiple(self, kind: str, monomial: Key, factor: Fraction) -> tuple[Sum, int]:
        """Return the unit of an angle or exponent and how often it is contained.

        Raises:
            ValueError: If the multiple is too large.

        References:
            [EQ-SYM-LIFT-001]. All multiples of a monomial share a unit.

        """
        key = (kind, monomial)
        unit = self.needs.setdefault(key, abs(factor))
        times = factor / unit
        if times.denominator != 1:
            self.needs[key] = _common_part(unit, abs(factor))
            raise _RepeatError
        if abs(times) > _MULTIPLE:
            raise ValueError(
                f"the multiples of an argument of {kind} are more than {_MULTIPLE} "
                "times the smallest one"
            )
        return {monomial: unit}, times.numerator

    @_equation("EQ-SYM-LIFT-001")
    def exponential(self, argument: Sum) -> Sum:
        """Return ``exp`` of a sum as a product of variables.

        References:
            [EQ-SYM-LIFT-001]. ``exp(a + b) = exp(a) exp(b)``.

        """
        result: Sum = {(): Fraction(1)}
        for monomial, factor in sorted(argument.items()):
            unit, times = self.multiple("exp", monomial, factor)
            if times < 0:
                unit = {k: -v for k, v in unit.items()}
            place = self.variable("exp", (_frozen(unit),), 1)
            result = _times(result, {((place, abs(times)),): Fraction(1)})
        return result

    @_equation("EQ-SYM-LIFT-001")
    def circle(self, argument: Sum) -> tuple[Sum, Sum]:
        """Return cosine and sine of a sum.

        References:
            [EQ-SYM-LIFT-001]. The addition theorem for every term and multiple.

        """
        cosine: Sum = {(): Fraction(1)}
        sine: Sum = {}
        for monomial, factor in sorted(argument.items()):
            unit, times = self.multiple("sin", monomial, factor)
            frozen = (_frozen(unit),)
            s: Sum = {((self.variable("sin", frozen, 1), 1),): Fraction(1)}
            c: Sum = {((self.variable("cos", frozen, 1), 1),): Fraction(1)}
            if times < 0:
                s = {k: -v for k, v in s.items()}
            for _ in range(abs(times)):
                cosine, sine = (
                    _plus(_times(cosine, c), _times(sine, s), Fraction(-1)),
                    _plus(_times(sine, c), _times(cosine, s)),
                )
        return cosine, sine

    @_equation("EQ-SYM-LIFT-001")
    def terms(self, value: Any) -> Sum:
        """Return a value of the evaluation as a sum of monomials.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        if isinstance(value, _Lifted):
            return value.sum()
        number = read_number(value)
        return {(): number} if number else {}

    @_equation("EQ-SYM-LIFT-001")
    def helpers(self, item: tuple[str, tuple[Frozen, ...], int]) -> list[int]:
        """Return the variables that the derivative of a variable needs.

        References:
            [EQ-SYM-LIFT-001]. The rules of the derivatives.

        """
        kind, arguments, _ = item
        base = helper_base(kind, tuple(dict(a) for a in arguments))
        if base is None:
            if kind in ("sin", "cos"):
                return [self.variable(k, arguments, 1) for k in ("sin", "cos")]
            return []
        return [self.root(_frozen(base[0]), base[1])[0]]

    @_equation("EQ-SYM-LIFT-001")
    def finished(
        self, values: Sequence[Sequence[Sum]], names: Sequence[str]
    ) -> Lifting:
        """Return the outputs with the variables that they need.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        used: set[int] = set()
        waiting = [p for row in values for t in row for key in t for p, _ in key]
        while waiting:
            place = waiting.pop()
            if place in used or place < self.count:
                continue
            used.add(place)
            item = self.items[place - self.count]
            waiting.extend(self.helpers(item))
            waiting.extend(p for a in item[1] for key, _ in a for p, _ in key)
        order = [*range(self.count), *sorted(used)]
        places = {old: new for new, old in enumerate(order)}
        size = len(order)
        chosen = [self.items[p - self.count] for p in order[self.count :]]
        titles = [*names, *_titles([kind for kind, _, _ in chosen], names)]

        definitions = []
        for title, (kind, arguments, degree) in zip(
            titles[self.count :], chosen, strict=True
        ):
            parts = tuple(_fixed(dict(a), places, size) for a in arguments)
            words = ", ".join(written(p, titles) for p in parts)
            text = f"({words})^(-1/{degree})" if degree > 1 else f"1/({words})"
            if kind == "log":
                text = f"log|{words}|"
            elif kind != "root":
                text = f"{kind}({words})"
            definitions.append(
                Definition(title, kind, parts, degree, f"{title} = {text}")
            )
        outputs = tuple(
            tuple(_fixed(terms, places, size) for terms in row) for row in values
        )
        return Lifting(tuple(titles), outputs, tuple(definitions))


@_equation("EQ-SYM-LIFT-001")
def helper_base(kind: str, arguments: tuple[Any, ...]) -> tuple[Any, int] | None:
    """Return the argument and degree of the root in the derivative of a function.

    The arguments are sums of monomials. ``log`` needs ``1/g``, ``atan`` needs
    ``1/(1 + g^2)`` and so on.

    References:
        [EQ-SYM-LIFT-001]. The rules of the derivatives.

    """
    one: Sum = {(): Fraction(1)}
    if kind == "log":
        return arguments[0], 1
    if kind == "atan":
        return _plus(one, _times(arguments[0], arguments[0])), 1
    if kind in ("asin", "acos"):
        return _plus(one, _times(arguments[0], arguments[0]), Fraction(-1)), 2
    if kind == "atan2":
        first, second = (_times(a, a) for a in arguments)
        return _plus(first, second), 1
    return None


@_equation("EQ-OPT-POLY-001")
def _fixed(terms: Sum, places: Mapping[int, int], size: int) -> Polynomial:
    """Return a sum of monomials as a polynomial of all variables.

    References:
        [EQ-OPT-POLY-001]. No equation is evaluated.

    """
    table = {}
    for key, value in terms.items():
        index = [0] * size
        for place, k in key:
            index[places[place]] = k
        table[tuple(index)] = value
    return Polynomial(size, table)


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _titles(kinds: Sequence[str], taken: Sequence[str]) -> list[str]:
    """Return names for the additional variables.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

    """
    letters = [_LETTERS[kind] for kind in kinds]
    found: list[str] = []
    for place, letter in enumerate(letters):
        if letters.count(letter) == 1 and letter not in taken:
            found.append(letter)
            continue
        number = letters[:place].count(letter) + 1
        while f"{letter}{number}" in (*taken, *found):
            number += 1
        found.append(f"{letter}{number}")
    return found


class _Lifted(_TapeOperand):
    """A value of a program: a sum of monomials or a power of such a sum.

    Args:
        book: The additional variables of this evaluation.
        terms: The sum, or ``None`` for a power.
        power: Factor, base and exponent of a power.

    References:
        [EQ-SYM-LIFT-001].

    """

    __slots__ = ("_terms", "book", "power")

    @_equation("EQ-SYM-LIFT-001")
    def __init__(
        self,
        book: _Book,
        terms: Sum | None,
        power: tuple[Fraction, Sum, Fraction] | None = None,
    ) -> None:
        """Store the value.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        self.book = book
        self._terms = terms
        self.power = power

    @_equation("EQ-SYM-LIFT-001")
    def sum(self) -> Sum:
        """Return the value as a sum of monomials.

        References:
            [EQ-SYM-LIFT-001]. A power is expanded with a variable for its root.

        """
        if self._terms is None:
            assert self.power is not None
            factor, base, exponent = self.power
            grown = self.book.power(base, exponent)
            self._terms = {key: factor * v for key, v in grown.items()}
        return self._terms

    @_equation("EQ-SYM-LIFT-001")
    def _of(self, factor: Fraction, base: Sum, exponent: Fraction) -> _Lifted:
        """Return ``factor * base^exponent``, simplified if the exponent is zero.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        if exponent == 0:
            return _Lifted(self.book, {(): factor})
        return _Lifted(self.book, None, (factor, base, exponent))

    @_equation("EQ-SYM-LIFT-001")
    def _other(self, value: Any) -> _Lifted | None:
        """Return an operand as a value of this evaluation.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        if isinstance(value, _Lifted):
            return value
        try:
            number = read_number(value)
        except TypeError:
            return None
        return _Lifted(self.book, {(): number} if number else {})

    @_equation("EQ-SYM-LIFT-001")
    def __add__(self, other: Any) -> Any:
        """Return the sum.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        right = self._other(other)
        if right is None:
            return NotImplemented
        return _Lifted(self.book, _plus(self.sum(), right.sum()))

    __radd__ = __add__

    @_equation("EQ-SYM-LIFT-001")
    def __sub__(self, other: Any) -> Any:
        """Return the difference.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        right = self._other(other)
        if right is None:
            return NotImplemented
        return _Lifted(self.book, _plus(self.sum(), right.sum(), Fraction(-1)))

    @_equation("EQ-SYM-LIFT-001")
    def __rsub__(self, other: Any) -> Any:
        """Return the difference with exchanged operands.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        return -self + other

    @_equation("EQ-SYM-LIFT-001")
    def __neg__(self) -> _Lifted:
        """Return the value with the other sign.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        if self.power is not None:
            factor, base, exponent = self.power
            return self._of(-factor, base, exponent)
        return _Lifted(self.book, {k: -v for k, v in self.sum().items()})

    @_equation("EQ-SYM-LIFT-001")
    def __mul__(self, other: Any) -> Any:
        """Return the product; powers of one base stay together.

        References:
            [EQ-SYM-LIFT-001]. ``g^a g^b = g^(a + b)``.

        """
        right = self._other(other)
        if right is None:
            return NotImplemented
        for a, b in ((self, right), (right, self)):
            if a.power is None:
                continue
            factor, base, exponent = a.power
            if b.power is not None and b.power[1] == base:
                return self._of(factor * b.power[0], base, exponent + b.power[2])
            ratio = _ratio(b.sum(), {(): Fraction(1)}) if b.power is None else None
            if ratio is not None:
                return self._of(factor * ratio, base, exponent)
            ratio = _ratio(b.sum(), base) if b.power is None else None
            if ratio is not None:
                return self._of(factor * ratio, base, exponent + 1)
        if self.power is None and right.power is None and len(self.sum()) > 1:
            ratio = _ratio(right.sum(), self.sum())
            if ratio is not None:
                return self._of(ratio, self.sum(), Fraction(2))
        return _Lifted(self.book, _times(self.sum(), right.sum()))

    __rmul__ = __mul__

    @_equation("EQ-SYM-LIFT-001")
    def _inverse(self) -> _Lifted:
        """Return one divided by the value.

        Raises:
            ZeroDivisionError: If the value is the number zero.

        References:
            [EQ-SYM-LIFT-001]. A power gets the opposite exponent.

        """
        if self.power is not None:
            factor, base, exponent = self.power
            return self._of(1 / factor, base, -exponent)
        terms = self.sum()
        if not terms:
            raise ZeroDivisionError("division by zero")
        if len(terms) > 1:
            return self._of(Fraction(1), terms, Fraction(-1))
        ((key, factor),) = terms.items()
        result = _Lifted(self.book, {(): 1 / factor})
        for place, k in key:
            result = result * self._inverse_variable(place, k)
        return result

    @_equation("EQ-SYM-LIFT-001")
    def _inverse_variable(self, place: int, exponent: int) -> _Lifted:
        """Return a negative power of one variable.

        References:
            [EQ-SYM-LIFT-001]. ``1/g^(-1/b) = g^(1/b)`` and ``1/exp(u) = exp(-u)``.

        """
        if place >= self.book.count:
            kind, arguments, degree = self.book.items[place - self.book.count]
            base = dict(arguments[0])
            if kind == "root":
                return self._of(Fraction(1), base, Fraction(exponent, degree))
            if kind == "exp":
                opposite = {k: -exponent * v for k, v in base.items()}
                return _Lifted(self.book, self.book.exponential(opposite))
        single: Sum = {((place, 1),): Fraction(1)}
        return self._of(Fraction(1), single, Fraction(-exponent))

    @_equation("EQ-SYM-LIFT-001")
    def __truediv__(self, other: Any) -> Any:
        """Return the quotient.

        References:
            [EQ-SYM-LIFT-001]. The product with the inverse.

        """
        right = self._other(other)
        return NotImplemented if right is None else self * right._inverse()

    @_equation("EQ-SYM-LIFT-001")
    def __rtruediv__(self, other: Any) -> Any:
        """Return the quotient with exchanged operands.

        References:
            [EQ-SYM-LIFT-001]. The product with the inverse.

        """
        return self._inverse() * other

    @_equation("EQ-SYM-LIFT-001")
    def __pow__(self, exponent: Any) -> Any:
        """Return a power with a rational exponent.

        Raises:
            TypeError: If the exponent is not a simple fraction.

        References:
            [EQ-SYM-LIFT-001]. ``(g^a)^r = g^(a r)`` where this holds for real numbers.

        """
        r = _simple(exponent)
        if self.power is not None:
            factor, base, e = self.power
            odd = e.denominator > 1 or e.numerator % 2 == 1
            if r.denominator == 1:
                return self._of(factor**r.numerator, base, e * r)
            if odd and factor == 1:
                return self._of(factor, base, e * r)
        elif r.denominator == 1:
            if r < 0:
                return self._inverse() ** -r
            if r > 1 and len(self.sum()) > 1:
                return self._of(Fraction(1), self.sum(), r)
            return _Lifted(self.book, _to_power(self.sum(), r.numerator))
        terms = self.sum()
        if set(terms) <= {()}:
            raise TypeError("a root of a number has no exact value here")
        return self._of(Fraction(1), terms, r)

    @_equation("EQ-SYM-LIFT-001")
    def __rpow__(self, base: Any) -> Any:
        """Refuse a power with a variable exponent.

        Raises:
            TypeError: Always; ``admath.exp`` has a polynomial form.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        raise TypeError("write a power with a variable exponent with admath.exp")

    @_equation("EQ-SYM-LIFT-001")
    def __abs__(self) -> Any:
        """Refuse the absolute value.

        Raises:
            TypeError: Always; it has no polynomial form.

        References:
            [EQ-SYM-LIFT-001]. No equation is evaluated.

        """
        raise TypeError("abs has no exact polynomial form")

    @_equation("EQ-SYM-LIFT-001")
    def _admath(self, name: str, arguments: tuple[object, ...]) -> Any:
        """Return an elementary function of the value.

        Raises:
            TypeError: If the function has no exact polynomial form.

        References:
            [EQ-SYM-LIFT-001]. A variable is introduced for every function.

        """
        book = self.book
        if name in ("atan2", "hypot"):
            parts = [book.terms(a) for a in arguments]
            if name == "hypot":
                squares: Sum = {}
                for part in parts:
                    squares = _plus(squares, _times(part, part))
                return self._of(Fraction(1), squares, Fraction(1, 2))
            keys = tuple(_frozen(p) for p in parts)
            return self._single("atan2", keys)
        if name == "pow":
            return self ** arguments[1]
        if name == "sqrt":
            return self ** Fraction(1, 2)
        if len(arguments) != 1:
            raise TypeError(f"{name} has no exact polynomial form")
        if name in ("log", "log1p"):
            shifted = self if name == "log" else self + 1
            if name == "log" and self.power is not None and self.power[0] == 1:
                _, base, exponent = self.power
                return exponent * self._single("log", (_frozen(base),))
            return self._single("log", (_frozen(shifted.sum()),))
        terms = self.sum()
        if name in ("exp", "expm1", "sinh", "cosh"):
            grown = _Lifted(book, book.exponential(terms))
            if name in ("exp", "expm1"):
                return grown if name == "exp" else grown - 1
            back = book.exponential({k: -v for k, v in terms.items()})
            sign = 1 if name == "cosh" else -1
            return (grown + sign * _Lifted(book, back)) * Fraction(1, 2)
        if name in ("sin", "cos", "tan"):
            cosine, sine = (_Lifted(book, part) for part in book.circle(terms))
            return {"sin": sine, "cos": cosine}.get(name) or sine / cosine
        if name in ("tanh", "atan", "asin", "acos"):
            return self._single(name, (_frozen(terms),))
        raise TypeError(f"{name} has no exact polynomial form")

    @_equation("EQ-SYM-LIFT-001")
    def _single(self, kind: str, arguments: tuple[Frozen, ...]) -> _Lifted:
        """Return the variable for one function of one argument.

        References:
            [EQ-SYM-LIFT-001]. No other equation is evaluated.

        """
        place = self.book.variable(kind, arguments, 1)
        self.book.helpers((kind, arguments, 1))
        return _Lifted(self.book, {((place, 1),): Fraction(1)})


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _ratio(a: Sum, b: Sum) -> Fraction | None:
    """Return ``a / b`` if one is a multiple of the other.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

    """
    if not a or set(a) != set(b):
        return None
    key = next(iter(a))
    ratio = a[key] / b[key]
    return ratio if all(v == ratio * b[k] for k, v in a.items()) else None


@_source("REF-GRIEWANK-WALTHER-2008", where=None, relation="background")
def _simple(exponent: Any) -> Fraction:
    """Return an exponent as a simple fraction.

    Raises:
        TypeError: If it is not a number that equals one in floats.

    References:
        [REF-GRIEWANK-WALTHER-2008]. No numbered equation is evaluated.

    """
    if isinstance(exponent, bool) or not isinstance(exponent, (int, float, Fraction)):
        raise TypeError("exponents must be numbers")
    if isinstance(exponent, float):
        if not math.isfinite(exponent):
            raise TypeError("exponents must be finite")
        nearest = Fraction(exponent).limit_denominator(60)
        if float(nearest) != exponent:
            raise TypeError(f"the exponent {exponent} is not a simple fraction")
        return nearest
    return Fraction(exponent)
