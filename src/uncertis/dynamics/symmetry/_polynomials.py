"""Ideals, derivations and readable text for polynomials with fractions.

Main entry points:
    ``Ideal``: polynomials that vanish on a set, with one normal form for every class.
    ``derived``: the derivative along a vector field with polynomial components.
    ``combined``: a sum of polynomials with weights.
    ``written``: a polynomial as text with given names of the variables.
    ``read_number``: a number of a program as a fraction.

Assumptions:
    There are few relations of low degree. The call stops with an error when their
    basis of Groebner needs too much work.

Common pitfalls:
    - A float is read as the decimal number that Python prints for it, so ``0.1`` is one
      tenth here. ``1 / 3`` in floats is ``0.3333333333333333``, not one third.

References:
    [EQ-SYM-GEN-001], [REF-PARRILO-2003].

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from fractions import Fraction
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.numerics.optimize.polynomial import Polynomial

__all__ = ["Ideal", "combined", "derived", "read_number", "written"]

Index = tuple[int, ...]
Terms = dict[Index, Fraction]

#: Pairs of polynomials that are examined before the basis is given up.
_PAIRS = 2000


@_source("REF-PARRILO-2003", where=None, relation="background")
def read_number(value: Any) -> Fraction:
    """Return a constant of a program as a fraction.

    A float is read as the shortest decimal number that stands for it.

    Raises:
        TypeError: If the value is not a real number.
        ValueError: If it is not finite.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    if isinstance(value, bool) or not isinstance(value, (int, float, Fraction)):
        raise TypeError(f"no exact value for a constant of type {type(value).__name__}")
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError("constants must be finite")
        return Fraction(repr(value))
    return Fraction(value)


@_equation("EQ-SYM-GEN-001")
def derived(field: Sequence[Polynomial], value: Polynomial) -> Polynomial:
    """Return ``sum_i f_i d_i p``.

    References:
        [EQ-SYM-GEN-001]. The part without noise.

    """
    total = Polynomial(value.dimension, {})
    for i, component in enumerate(field):
        slope = value.derivative(i)
        if slope.coefficients and component.coefficients:
            total = total + component * slope
    return total


@_equation("EQ-OPT-POLY-001")
def combined(
    weights: Iterable[Fraction], parts: Sequence[Polynomial], dimension: int
) -> Polynomial:
    """Return the sum of polynomials with weights.

    References:
        [EQ-OPT-POLY-001]. The coefficients are added.

    """
    table: Terms = {}
    for weight, part in zip(weights, parts, strict=True):
        if weight:
            for index, value in part.coefficients.items():
                table[index] = table.get(index, Fraction(0)) + weight * value
    return Polynomial(dimension, table)


@_source("REF-PARRILO-2003", where=None, relation="background")
def written(value: Polynomial, names: Sequence[str]) -> str:
    """Return a polynomial as text, the terms by falling degree.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    parts: list[str] = []
    for index, number in sorted(
        value.coefficients.items(), key=lambda t: (-sum(t[0]), tuple(-k for k in t[0]))
    ):
        factors = [
            name if k == 1 else f"{name}^{k}"
            for name, k in zip(names, index, strict=True)
            if k
        ]
        size = abs(number)
        if size != 1 or not factors:
            factors.insert(0, str(size))
        sign = "-" if number < 0 else "+"
        parts.append(f"{sign} {'*'.join(factors)}")
    text = " ".join(parts) or "0"
    if text.startswith("+ "):
        return text[2:]
    return "-" + text[2:] if text.startswith("- ") else text


@_source("REF-PARRILO-2003", where=None, relation="background")
def _order(index: Index) -> tuple[int, Index]:
    """Return the key of the graded reverse lexicographic order.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    return sum(index), tuple(-k for k in reversed(index))


@_source("REF-PARRILO-2003", where=None, relation="background")
def _divides(small: Index, large: Index) -> bool:
    """Say whether a monomial divides another one.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    return all(a <= b for a, b in zip(small, large, strict=True))


class Ideal:
    """All combinations of some polynomials, with a normal form for every class.

    Two polynomials agree at all points where the given ones are zero if their normal
    forms agree.

    Args:
        dimension: Number of variables.
        relations: Polynomials that are zero.

    Raises:
        ArithmeticError: If the basis needs too much work.
        ValueError: If the relations contradict each other.

    References:
        [EQ-SYM-GEN-001], [REF-PARRILO-2003].

    """

    __slots__ = ("_forms", "basis", "dimension")

    @_equation("EQ-SYM-GEN-001")
    @_source("REF-PARRILO-2003", where=None, relation="background")
    def __init__(self, dimension: int, relations: Iterable[Polynomial] = ()) -> None:
        """Compute the reduced basis of Groebner.

        References:
            [EQ-SYM-GEN-001], [REF-PARRILO-2003].

        """
        self.dimension = dimension
        self._forms: dict[Index, Terms] = {}
        self.basis: tuple[tuple[Index, Terms], ...] = ()
        given = [dict(p.coefficients) for p in relations if p.coefficients]
        if given:
            self.basis = _reduced_basis(given)
            if any(not any(lead) for lead, _ in self.basis):
                raise ValueError("the relations contradict each other")

    @_equation("EQ-SYM-GEN-001")
    def __bool__(self) -> bool:
        """Say whether there is a relation.

        References:
            [EQ-SYM-GEN-001]. No equation is evaluated.

        """
        return bool(self.basis)

    @_equation("EQ-SYM-GEN-001")
    def standard(self, index: Index) -> bool:
        """Say whether a monomial is its own normal form.

        References:
            [EQ-SYM-GEN-001]. No equation is evaluated.

        """
        return not any(_divides(lead, index) for lead, _ in self.basis)

    @_equation("EQ-SYM-GEN-001")
    def normal(self, value: Polynomial) -> Polynomial:
        """Return the normal form of a polynomial.

        References:
            [EQ-SYM-GEN-001]. Leading monomials of relations are replaced.

        """
        if not self.basis:
            return value
        table: Terms = {}
        for index, number in value.coefficients.items():
            for other, factor in self._form(index).items():
                table[other] = table.get(other, Fraction(0)) + number * factor
        return Polynomial(self.dimension, table)

    @_equation("EQ-SYM-GEN-001")
    def _form(self, index: Index) -> Terms:
        """Return the normal form of a monomial and remember it.

        References:
            [EQ-SYM-GEN-001]. One step of the division and the forms of its result.

        """
        known = self._forms.get(index)
        if known is not None:
            return known
        for lead, rest in self.basis:
            if _divides(lead, index):
                quotient = tuple(a - b for a, b in zip(index, lead, strict=True))
                table: Terms = {}
                for part, number in rest.items():
                    shifted = tuple(a + b for a, b in zip(part, quotient, strict=True))
                    for other, factor in self._form(shifted).items():
                        value = table.get(other, Fraction(0)) + number * factor
                        if value:
                            table[other] = value
                        else:
                            table.pop(other, None)
                self._forms[index] = table
                return table
        self._forms[index] = {index: Fraction(1)}
        return self._forms[index]


@_source("REF-PARRILO-2003", where=None, relation="background")
def _divided(value: Terms, basis: Sequence[tuple[Index, Terms]]) -> Terms:
    """Return the remainder after division by monic polynomials.

    Each divisor is given by its leading monomial and minus its other terms.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    rest, done = dict(value), {}
    while rest:
        index = max(rest, key=_order)
        number = rest.pop(index)
        for lead, tail in basis:
            if _divides(lead, index):
                quotient = tuple(a - b for a, b in zip(index, lead, strict=True))
                for part, factor in tail.items():
                    place = tuple(a + b for a, b in zip(part, quotient, strict=True))
                    new = rest.get(place, Fraction(0)) + number * factor
                    if new:
                        rest[place] = new
                    else:
                        rest.pop(place, None)
                break
        else:
            done[index] = number
    return done


@_source("REF-PARRILO-2003", where=None, relation="background")
def _monic(value: Terms) -> tuple[Index, Terms]:
    """Return the leading monomial and minus the other terms, after scaling.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    lead = max(value, key=_order)
    scale = value[lead]
    return lead, {i: -v / scale for i, v in value.items() if i != lead}


@_source("REF-PARRILO-2003", where=None, relation="background")
def _reduced_basis(
    given: Sequence[Mapping[Index, Fraction]],
) -> tuple[tuple[Index, Terms], ...]:
    """Return the reduced basis of Groebner by the algorithm of Buchberger.

    Raises:
        ArithmeticError: If too many pairs are left.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    basis: list[tuple[Index, Terms]] = []
    pairs: dict[tuple[int, int], Index] = {}
    waiting = [dict(g) for g in given]
    work = 0
    while waiting or pairs:
        if waiting:
            rest = _divided(waiting.pop(), basis)
        else:
            i, j = min(pairs, key=lambda p: (sum(pairs[p]), p))
            joint = pairs.pop((i, j))
            (a, rest_a), (b, rest_b) = basis[i], basis[j]
            if sum(joint) == sum(a) + sum(b) or _covered(basis, pairs, i, j, joint):
                continue
            work += 1
            if work > _PAIRS:
                raise ArithmeticError(
                    f"the {len(given)} relations between the variables need too much "
                    "work"
                )
            difference: Terms = {}
            for lead, tail, sign in ((a, rest_a, 1), (b, rest_b, -1)):
                for part, value in tail.items():
                    place = tuple(
                        p + m - q for p, m, q in zip(part, joint, lead, strict=True)
                    )
                    difference[place] = (
                        difference.get(place, Fraction(0)) + sign * value
                    )
            rest = _divided({k: v for k, v in difference.items() if v}, basis)
        if rest:
            new = _monic(rest)
            for i, (lead, _) in enumerate(basis):
                pairs[i, len(basis)] = tuple(
                    max(x, y) for x, y in zip(lead, new[0], strict=True)
                )
            basis.append(new)
    kept = [
        (lead, tail)
        for k, (lead, tail) in enumerate(basis)
        if not any(
            _divides(other, lead) and (other != lead or j < k)
            for j, (other, _) in enumerate(basis)
            if j != k
        )
    ]
    return tuple(
        sorted(((lead, _divided(tail, kept)) for lead, tail in kept), key=_lead_order)
    )


@_source("REF-PARRILO-2003", where=None, relation="background")
def _covered(
    basis: Sequence[tuple[Index, Terms]],
    pairs: Mapping[tuple[int, int], Index],
    i: int,
    j: int,
    joint: Index,
) -> bool:
    """Say whether a pair follows from two others that are done already.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    for k, (lead, _) in enumerate(basis):
        if k in (i, j) or not _divides(lead, joint):
            continue
        if (min(i, k), max(i, k)) not in pairs and (min(j, k), max(j, k)) not in pairs:
            return True
    return False


@_source("REF-PARRILO-2003", where=None, relation="background")
def _lead_order(item: tuple[Index, Terms]) -> tuple[int, Index]:
    """Return the key of the leading monomial.

    References:
        [REF-PARRILO-2003]. No numbered equation is evaluated.

    """
    return _order(item[0])
