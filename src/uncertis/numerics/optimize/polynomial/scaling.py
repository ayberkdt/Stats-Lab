"""Sizes of the variables of a polynomial problem, read from its coefficients.

A semidefinite program is solved to about eight digits. If ``x`` is measured in
metres and lies near ``1e7``, the coefficients of ``x^4`` and of ``x`` differ by
twenty orders of magnitude and nothing is left of these digits. The size at which
the terms of a polynomial balance each other does not depend on the units, and it
follows from the coefficients alone ([EQ-OPT-SOS-003]).

The corners ``c_i x_i^(d_i)`` of the polynomial are its highest pure powers. At a
level ``k`` the size ``s_i`` makes each of them equal to ``k``; ``k`` is the smallest
level at which no term inside the corners is larger. This is the bound for the zeros
of a polynomial in one variable, extended to several. Terms with tiny coefficients,
such as rounding errors, do not change it.

Main entry points:
    ``PolynomialUnits``: the sizes, the problem without units and the way back.

Assumptions:
    A variable has a pure power in some polynomial. Its size is taken as one
    otherwise.

Common pitfalls:
    - Sizes within a factor of four of one are not used, so that a problem that is
      already well scaled is solved as it was given.

References:
    [EQ-OPT-SOS-003], [REF-PARRILO-2003].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from uncertis._scimeta import equation as _equation
from uncertis.numerics.optimize.polynomial.algebra import Index, Polynomial

__all__ = ["PolynomialUnits"]


@_equation("EQ-OPT-SOS-003")
def _log2(value: Fraction) -> float:
    """Return the binary logarithm of a magnitude, also far outside of floats.

    References:
        [EQ-OPT-SOS-003]. Numerator and denominator are taken separately.

    """
    return math.log2(abs(value.numerator)) - math.log2(value.denominator)


@_equation("EQ-OPT-SOS-003")
def _corners(
    polynomial: Polynomial, constant: bool
) -> tuple[dict[int, tuple[int, float]], float | None] | None:
    """Return the highest pure powers and the level at which the terms balance.

    Args:
        polynomial: The polynomial.
        constant: Compare the constant term too.

    Returns:
        For every variable the exponent and the logarithm of its coefficient, and
        the logarithm of the level, or ``None`` for the level if all terms have the
        same weight. ``None`` if a variable has no pure power.

    References:
        [EQ-OPT-SOS-003]. A term with the exponents ``a`` has the weight ``sum_i
        a_i/d_i``.

    """
    tops: dict[int, tuple[int, float]] = {}
    present: set[int] = set()
    for index, value in polynomial.coefficients.items():
        places = [i for i, k in enumerate(index) if k]
        present.update(places)
        if len(places) == 1:
            i = places[0]
            if index[i] > tops.get(i, (0, 0.0))[0]:
                tops[i] = (index[i], _log2(value))
    if not present or present != set(tops):
        return None
    low, high = -math.inf, math.inf
    for index, value in polynomial.coefficients.items():
        if not constant and not any(index):
            continue
        weight = sum(k / tops[i][0] for i, k in enumerate(index) if k)
        shift = _log2(value) - sum(
            k * tops[i][1] / tops[i][0] for i, k in enumerate(index) if k
        )
        if weight < 1.0 - 1e-9:
            low = max(low, shift / (1.0 - weight))
        elif weight > 1.0 + 1e-9:
            high = min(high, shift / (1.0 - weight))
    if low > -math.inf:
        return tops, low if low <= high else 0.5 * (low + high)
    return tops, high if high < math.inf else None


@_equation("EQ-OPT-SOS-003")
def _sizes(
    objective: Polynomial, conditions: Sequence[Polynomial], constant: bool
) -> list[float]:
    """Return the logarithms of the sizes of the variables.

    References:
        [EQ-OPT-SOS-003]. The smallest size that some polynomial gives is taken.

    """
    n = objective.dimension
    strong: dict[int, float] = {}
    even = []
    for polynomial, whole in ((objective, constant), *((q, True) for q in conditions)):
        found = _corners(polynomial, whole)
        if found is None:
            continue
        tops, level = found
        if level is None:
            even.append(tops)
            continue
        for i, (degree, log) in tops.items():
            size = (level - log) / degree
            strong[i] = min(size, strong.get(i, math.inf))
    # A homogeneous polynomial relates the sizes, but does not give their level.
    for tops in even:
        known = [log + k * strong[i] for i, (k, log) in tops.items() if i in strong]
        level = (
            math.fsum(known) / len(known)
            if known
            else math.fsum(log / k for k, log in tops.values())
            / math.fsum(1.0 / k for k, _ in tops.values())
        )
        for i, (degree, log) in tops.items():
            strong.setdefault(i, (level - log) / degree)
    return [strong.get(i, 0.0) for i in range(n)]


@_equation("EQ-OPT-SOS-003")
def _largest(polynomial: Polynomial, sizes: Sequence[int], constant: bool) -> float:
    """Return the logarithm of the largest term at the sizes.

    References:
        [EQ-OPT-SOS-003]. The terms are compared.

    """
    return max(
        (
            _log2(value) + sum(k * s for k, s in zip(index, sizes, strict=True))
            for index, value in polynomial.coefficients.items()
            if constant or any(index)
        ),
        default=0.0,
    )


@dataclass(frozen=True, slots=True)
class PolynomialUnits:
    """Sizes of variables, objective and conditions as exponents of two.

    Attributes:
        variables: Size of every variable.
        objective: Size of the objective.
        conditions: Size of every condition.

    References:
        [EQ-OPT-SOS-003].

    """

    variables: tuple[int, ...]
    objective: int
    conditions: tuple[int, ...]

    @classmethod
    @_equation("EQ-OPT-SOS-003")
    def of(
        cls,
        objective: Polynomial,
        conditions: Sequence[Polynomial],
        *,
        constant: bool,
        sizes: Sequence[int] | None = None,
    ) -> PolynomialUnits:
        """Return the sizes of a problem.

        Args:
            objective: The objective.
            conditions: Polynomials that are not negative or zero on the set.
            constant: The constant term of the objective matters.
            sizes: Exponents of the sizes of the variables, if they are known.

        References:
            [EQ-OPT-SOS-003]. Small exponents are replaced by zero.

        """
        if sizes is None:
            logs = _sizes(objective, conditions, constant)
            near = all(abs(v) <= 2.0 for v in logs)
            sizes = [0 if near else round(v) for v in logs]
        tops = [
            _largest(objective, sizes, constant),
            *(_largest(q, sizes, True) for q in conditions),
        ]
        factors = [0 if abs(v) <= 3.0 else round(v) for v in tops]
        return cls(tuple(sizes), factors[0], tuple(factors[1:]))

    @property
    @_equation("EQ-OPT-SOS-003")
    def trivial(self) -> bool:
        """Return whether nothing is changed.

        References:
            [EQ-OPT-SOS-003]. All exponents are zero.

        """
        return not (any(self.variables) or self.objective or any(self.conditions))

    @_equation("EQ-OPT-SOS-003")
    def reduced(self, polynomial: Polynomial, factor: int) -> Polynomial:
        """Return a polynomial in the divided variables, divided by its size.

        References:
            [EQ-OPT-SOS-003]. Every coefficient is multiplied by a power of two.

        """
        return Polynomial(
            polynomial.dimension,
            {
                index: value * Fraction(2) ** (self._power(index) - factor)
                for index, value in polynomial.coefficients.items()
            },
        )

    @_equation("EQ-OPT-SOS-003")
    def _power(self, index: Index) -> int:
        """Return the exponent of two of a monomial at the sizes.

        References:
            [EQ-OPT-SOS-003]. The exponents are summed.

        """
        return sum(k * s for k, s in zip(index, self.variables, strict=True))

    @_equation("EQ-OPT-SOS-003")
    def gram(
        self,
        basis: Sequence[Index],
        matrix: Sequence[Sequence[Fraction]],
        factor: int,
    ) -> tuple[tuple[Fraction, ...], ...]:
        """Return the matrix of a sum of squares for the variables of the user.

        Args:
            basis: The monomials.
            matrix: The matrix for the divided variables.
            factor: Exponent of two of the size of the condition that it multiplies;
                zero for the first matrix.

        References:
            [EQ-OPT-SOS-003]. A monomial of the divided variables is a multiple of
            that of the user.

        """
        powers = [self._power(index) for index in basis]
        return tuple(
            tuple(
                value * Fraction(2) ** (self.objective - factor - a - b)
                for value, b in zip(row, powers, strict=True)
            )
            for row, a in zip(matrix, powers, strict=True)
        )

    @_equation("EQ-OPT-SOS-003")
    def multiple(self, polynomial: Polynomial, factor: int) -> Polynomial:
        """Return the multiplier of an equality for the variables of the user.

        References:
            [EQ-OPT-SOS-003]. The inverse of :meth:`reduced`.

        """
        return Polynomial(
            polynomial.dimension,
            {
                index: value
                * Fraction(2) ** (self.objective - factor - self._power(index))
                for index, value in polynomial.coefficients.items()
            },
        )
