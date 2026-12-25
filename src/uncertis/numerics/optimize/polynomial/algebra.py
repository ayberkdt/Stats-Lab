"""Polynomials in several variables with rational coefficients.

Main entry points:
    ``Polynomial``: arithmetic, derivatives and evaluation.
    ``Polynomial.from_function``: the exact polynomial of a Python function.

Assumptions:
    Coefficients given as floats are taken at their exact binary value.

Common pitfalls:
    - ``0.1`` is not one tenth. Pass ``Fraction(1, 10)`` where that matters.

References:
    [EQ-OPT-POLY-001], [REF-PARRILO-2003].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.numerics.autodiff.graph import trace_program

__all__ = ["Polynomial", "monomials"]

Index = tuple[int, ...]


@_source("REF-PARRILO-2003", where=None, relation="background")
def monomials(dimension: int, highest: int, lowest: int = 0) -> list[Index]:
    """Return the exponents of all monomials with a degree in a range.

    They are ordered by degree and then lexicographically.

    Args:
        dimension: Number of variables.
        highest: Largest degree.
        lowest: Smallest degree.

    References:
        [REF-PARRILO-2003]. No mathematical equation is evaluated.

    """
    found = []
    for degree in range(lowest, highest + 1):
        for chosen in itertools.combinations_with_replacement(range(dimension), degree):
            index = [0] * dimension
            for i in chosen:
                index[i] += 1
            found.append(tuple(index))
    return found


class Polynomial:
    """A polynomial as a table of rational coefficients.

    Args:
        dimension: Number of variables.
        coefficients: Coefficients by exponents; zeros are dropped.

    References:
        [EQ-OPT-POLY-001], [REF-PARRILO-2003].

    """

    __slots__ = ("coefficients", "dimension")

    @_equation("EQ-OPT-POLY-001")
    def __init__(
        self, dimension: int, coefficients: Mapping[Index, Fraction | float | int]
    ) -> None:
        """Store the nonzero coefficients as fractions.

        Raises:
            ValueError: If an index does not fit or a coefficient is not finite.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        self.dimension = dimension
        table = {}
        for index, value in coefficients.items():
            if len(index) != dimension or min(index, default=0) < 0:
                raise ValueError("an exponent does not fit the number of variables")
            exact = Fraction(value)
            if exact:
                table[tuple(index)] = exact
        self.coefficients: dict[Index, Fraction] = table

    @classmethod
    @_equation("EQ-OPT-POLY-001")
    def from_function(
        cls, function: Callable[[Sequence[Any]], Any], dimension: int
    ) -> Polynomial:
        """Return the polynomial that a function computes.

        Args:
            function: Written with ``+``, ``-``, ``*``, powers with whole
                exponents and division by numbers.
            dimension: Number of variables.

        Raises:
            TypeError: If the function is not a polynomial.
            ValueError: If one of its constants is not finite.

        References:
            [EQ-OPT-POLY-001]. The recorded operations are run on polynomials.

        """
        program = trace_program(function, dimension)
        inputs = [cls.variable(dimension, i) for i in range(dimension)]
        try:
            value = program.evaluate(inputs, constant=Fraction)[0]
        except TypeError as error:
            raise TypeError("the function is not a polynomial") from error
        except OverflowError as error:
            raise ValueError("a constant of the function is not finite") from error
        return (
            value if isinstance(value, Polynomial) else cls.constant(dimension, value)
        )

    @classmethod
    @_equation("EQ-OPT-POLY-001")
    def constant(cls, dimension: int, value: Fraction | float | int) -> Polynomial:
        """Return a constant polynomial.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        return cls(dimension, {(0,) * dimension: value})

    @classmethod
    @_equation("EQ-OPT-POLY-001")
    def variable(cls, dimension: int, position: int) -> Polynomial:
        """Return one of the variables as a polynomial.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        if integer_at_least(position, "position", 0) >= dimension:
            raise ValueError("position must be below the dimension")
        return cls(dimension, {tuple(int(i == position) for i in range(dimension)): 1})

    @property
    @_equation("EQ-OPT-POLY-001")
    def degree(self) -> int:
        """Return the largest total degree, zero for the zero polynomial.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        return max(map(sum, self.coefficients), default=0)

    @_equation("EQ-OPT-POLY-001")
    def _other(self, value: object) -> Polynomial | None:
        """Return an operand as a polynomial in the same variables.

        Raises:
            ValueError: If the numbers of variables differ.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        if isinstance(value, Polynomial):
            if value.dimension != self.dimension:
                raise ValueError("the polynomials have different variables")
            return value
        if isinstance(value, int | float | Fraction):
            return Polynomial.constant(self.dimension, value)
        return None

    @_equation("EQ-OPT-POLY-001")
    def __add__(self, other: object) -> Polynomial:
        """Return the sum.

        References:
            [EQ-OPT-POLY-001]. Coefficients are added.

        """
        right = self._other(other)
        if right is None:
            return NotImplemented
        table = dict(self.coefficients)
        for index, value in right.coefficients.items():
            table[index] = table.get(index, Fraction(0)) + value
        return Polynomial(self.dimension, table)

    __radd__ = __add__

    @_equation("EQ-OPT-POLY-001")
    def __neg__(self) -> Polynomial:
        """Return the negative polynomial.

        References:
            [EQ-OPT-POLY-001]. Signs are changed.

        """
        return Polynomial(self.dimension, {k: -v for k, v in self.coefficients.items()})

    @_equation("EQ-OPT-POLY-001")
    def __sub__(self, other: object) -> Polynomial:
        """Return the difference.

        References:
            [EQ-OPT-POLY-001]. Coefficients are subtracted.

        """
        right = self._other(other)
        return NotImplemented if right is None else self + (-right)

    @_equation("EQ-OPT-POLY-001")
    def __rsub__(self, other: object) -> Polynomial:
        """Return the reflected difference.

        References:
            [EQ-OPT-POLY-001]. Coefficients are subtracted.

        """
        return (-self) + other

    @_equation("EQ-OPT-POLY-001")
    def __mul__(self, other: object) -> Polynomial:
        """Return the product.

        References:
            [EQ-OPT-POLY-001]. Every pair of terms contributes.

        """
        right = self._other(other)
        if right is None:
            return NotImplemented
        table: dict[Index, Fraction] = {}
        for i, a in self.coefficients.items():
            for j, b in right.coefficients.items():
                key = tuple(p + q for p, q in zip(i, j, strict=True))
                table[key] = table.get(key, Fraction(0)) + a * b
        return Polynomial(self.dimension, table)

    __rmul__ = __mul__

    @_equation("EQ-OPT-POLY-001")
    def __truediv__(self, other: object) -> Polynomial:
        """Return the quotient by a number.

        Raises:
            TypeError: If the divisor is not a number.

        References:
            [EQ-OPT-POLY-001]. Coefficients are divided.

        """
        if isinstance(other, Polynomial) and other.degree == 0:
            other = other.coefficients.get((0,) * self.dimension, Fraction(0))
        if not isinstance(other, int | float | Fraction):
            raise TypeError("a polynomial can be divided by a number only")
        return self * (1 / Fraction(other))

    @_equation("EQ-OPT-POLY-001")
    def __rtruediv__(self, other: object) -> Polynomial:
        """Refuse the division by a polynomial.

        Raises:
            TypeError: Always, unless the divisor is a constant.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        if self.degree == 0 and isinstance(other, int | float | Fraction):
            return Polynomial.constant(self.dimension, other) / self
        raise TypeError("a polynomial can be divided by a number only")

    @_equation("EQ-OPT-POLY-001")
    def __pow__(self, exponent: object) -> Polynomial:
        """Return a power with a whole exponent.

        Raises:
            TypeError: If the exponent is not a nonnegative whole number.

        References:
            [EQ-OPT-POLY-001]. Repeated squaring is used.

        """
        whole = isinstance(exponent, int) or (
            isinstance(exponent, float) and exponent.is_integer()
        )
        if not whole or exponent < 0:  # type: ignore[operator]
            raise TypeError("the exponent must be a whole number that is not negative")
        k = int(exponent)  # type: ignore[call-overload]
        result, base = Polynomial.constant(self.dimension, 1), self
        while k:
            if k & 1:
                result = result * base
            k >>= 1
            if k:
                base = base * base
        return result

    @_equation("EQ-OPT-POLY-001")
    def __eq__(self, other: object) -> bool:
        """Return whether all coefficients agree exactly.

        References:
            [EQ-OPT-POLY-001]. The tables are compared.

        """
        right = self._other(other)
        return right is not None and self.coefficients == right.coefficients

    @_equation("EQ-OPT-POLY-001")
    def __hash__(self) -> int:
        """Return a hash of the coefficients.

        References:
            [EQ-OPT-POLY-001]. No equation is evaluated.

        """
        return hash((self.dimension, frozenset(self.coefficients.items())))

    @_equation("EQ-OPT-POLY-001")
    def derivative(self, position: int) -> Polynomial:
        """Return the derivative with respect to one variable.

        References:
            [EQ-OPT-POLY-001]. ``(x^k)' = k x^(k-1)``.

        """
        table = {}
        for index, value in self.coefficients.items():
            k = index[position]
            if k:
                less = tuple(v - (i == position) for i, v in enumerate(index))
                table[less] = k * value
        return Polynomial(self.dimension, table)

    @_equation("EQ-OPT-POLY-001")
    def __call__(self, point: Sequence[Any]) -> Any:
        """Return the value at a point of numbers of any arithmetic.

        Floats are summed with one rounding per term; fractions are exact.

        References:
            [EQ-OPT-POLY-001]. The terms are added.

        """
        if len(point) != self.dimension:
            raise ValueError(f"point must have length {self.dimension}")
        floats = all(isinstance(v, float) for v in point)
        terms = []
        for index, value in self.coefficients.items():
            term: Any = float(value) if floats else value
            for v, k in zip(point, index, strict=True):
                if k:
                    term = term * v**k
            terms.append(term)
        if floats:
            return math.fsum(terms)
        return sum(terms[1:], terms[0]) if terms else Fraction(0)

    @_equation("EQ-OPT-POLY-001")
    def composed(self, inner: Sequence[Polynomial]) -> Polynomial:
        """Return the polynomial after a polynomial substitution.

        References:
            [EQ-OPT-POLY-001]. Every variable is replaced.

        """
        if len(inner) != self.dimension:
            raise ValueError("one polynomial per variable is needed")
        size = inner[0].dimension
        total = Polynomial(size, {})
        for index, value in self.coefficients.items():
            term = Polynomial.constant(size, value)
            for part, k in zip(inner, index, strict=True):
                if k:
                    term = term * part**k
            total = total + term
        return total

    @_source("REF-PARRILO-2003", where=None, relation="background")
    def __repr__(self) -> str:
        """Return the terms by falling degree.

        References:
            [REF-PARRILO-2003]. No mathematical equation is evaluated.

        """
        parts = []
        for index, value in sorted(
            self.coefficients.items(), key=lambda item: (-sum(item[0]), item[0])
        ):
            factors = [
                f"x{i}" if k == 1 else f"x{i}^{k}" for i, k in enumerate(index) if k
            ]
            size = f"{float(abs(value)):.6g}"
            if factors and abs(value) == 1:
                size = ""
            sign = "-" if value < 0 else "+"
            parts.append(f"{sign} " + "*".join([*([size] if size else []), *factors]))
        text = " ".join(parts) or "0"
        text = text[2:] if text.startswith("+ ") else text
        return f"Polynomial({text})"
