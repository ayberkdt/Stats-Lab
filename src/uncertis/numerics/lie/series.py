"""Products of exponentials as series of brackets.

``exp(X) exp(Y) = exp(Z)`` with ``Z = X + Y + [X, Y]/2 + ...``: every term is a bracket
of ``X`` and ``Y`` (Baker, Campbell, Hausdorff). The brackets are not independent. Here
they are written in the basis that belongs to the Lyndon words, so that every series has
one form only, and the coefficients are exact fractions ([EQ-LIE-BCH-001]).

Three uses:

- In a nilpotent algebra the series ends, and the group law is a polynomial
  (:func:`group_law`).
- In every normed algebra the part that is left out has a proved bound
  (:func:`logarithm_of_product`, [EQ-LIE-BCH-002]).
- A splitting method replaces the flow of a sum by a product of flows. Its order and the
  brackets of its leading error follow from the same series (:func:`splitting_error`).

Main entry points:
    ``LieSeries``: a series of brackets of a few letters.
    ``baker_campbell_hausdorff``, ``zassenhaus``, ``product_series``: such series.
    ``logarithm_of_product``: ``Z`` for given ``X`` and ``Y`` with a bound of the rest.
    ``group_law``: the exact product in a nilpotent algebra.
    ``splitting_error``: order and leading error of a product of flows.
    ``bracket_bound``: the smallest found ``m`` with ``|[x, y]| <= m |x| |y|``.

Assumptions:
    The letters are single characters, ordered as they are given.

Common pitfalls:
    - The series converges only for small ``X`` and ``Y``. The bound needs
      ``m (|X| + |Y|)`` below 2.17; outside the call refuses.
    - The coefficients depend on the basis of brackets. Tables in books often use
      another one; compare values, not coefficients.

References:
    [EQ-LIE-BCH-001], [EQ-LIE-BCH-002], [EQ-LIE-BCH-003], [EQ-LIE-BCH-004],
    [REF-BLANES-CASAS-2004], [REF-REUTENAUER-1993], [REF-CASAS-MURUA-2009].

"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, lru_cache
from typing import Any

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import source as _source
from uncertis.core._checks import finite_entries
from uncertis.numerics.lie.algebra import LieAlgebra, form_signature

__all__ = [
    "LieSeries",
    "SeriesValue",
    "SplittingError",
    "baker_campbell_hausdorff",
    "bracket_bound",
    "group_law",
    "logarithm_of_product",
    "product_series",
    "splitting_error",
    "zassenhaus",
]

Bracket = Callable[[Sequence[Any], Sequence[Any]], Sequence[Any]]
Words = dict[str, Any]
_ZERO = Fraction(0)

# Solutions y(r) <= value of y' = 2 + y/2 - (y/2) cot(y/2), y(0) = 0 (EQ-LIE-BCH-002).
# A test proves the pairs with interval arithmetic.
_MAJORANT_VALUES = (
    (1.0, 1.35),
    (1.5, 2.48),
    (1.9, 3.92),
    (2.05, 4.77),
    (2.15, 5.68),
    (2.17, 6.06),
)
_MAJORANT_TERMS = 40
_LARGEST_ORDER = 14


@dataclass(frozen=True)
class LieSeries:
    """A sum of brackets of letters, up to an order.

    Args:
        letters: The letters, in their order.
        order: Largest number of letters in a bracket.
        coefficients: The numbers of the Lyndon words. The word ``w = uv`` with the
            longest Lyndon word ``v`` at its end stands for the bracket ``[u, v]``.

    References:
        [EQ-LIE-BCH-001], [REF-REUTENAUER-1993].

    """

    letters: str
    order: int
    coefficients: Mapping[str, Any]

    @_equation("EQ-LIE-BCH-001")
    def part(self, degree: int) -> LieSeries:
        """Return the brackets with a given number of letters.

        References:
            [EQ-LIE-BCH-001]. No other equation is evaluated.

        """
        return LieSeries(
            self.letters,
            self.order,
            {w: c for w, c in self.coefficients.items() if len(w) == degree},
        )

    @_equation("EQ-LIE-BCH-001")
    def evaluate(
        self, values: Mapping[str, Sequence[Any]], bracket: Bracket
    ) -> tuple[Any, ...]:
        """Return the value for given vectors.

        Args:
            values: One vector for each letter.
            bracket: Function that returns the bracket of two vectors, for example
                :meth:`LieAlgebra.bracket`.

        References:
            [EQ-LIE-BCH-001]. No other equation is evaluated.

        """
        missing = set(self.letters) - set(values)
        if missing:
            raise ValueError(f"no value for the letter {sorted(missing)[0]!r}")
        known: dict[str, Sequence[Any]] = {k: tuple(values[k]) for k in self.letters}

        @_equation("EQ-LIE-BCH-001")
        def element(word: str) -> Sequence[Any]:
            """Return the bracket of a Lyndon word.

            References:
                [EQ-LIE-BCH-001]. No other equation is evaluated.

            """
            if word not in known:
                left, right = _halves(word)
                known[word] = bracket(element(left), element(right))
            return known[word]

        size = len(next(iter(known.values())))
        result: list[Any] = [0] * size
        # Small terms first: high degrees are small where the series is useful.
        for word in sorted(self.coefficients, key=lambda w: (-len(w), w)):
            number = self.coefficients[word]
            vector = element(word)
            if not all(isinstance(v, (int, Fraction)) for v in vector):
                number = float(number)
            result = [r + number * v for r, v in zip(result, vector, strict=True)]
        return tuple(result)

    @_equation("EQ-LIE-BCH-001")
    def __str__(self) -> str:
        """Return the series with written brackets.

        References:
            [EQ-LIE-BCH-001]. No equation is evaluated.

        """
        order = sorted(self.coefficients, key=lambda w: (len(w), w))
        parts = [
            _written(w) if c == 1 else f"{c} {_written(w)}"
            for w, c in ((w, self.coefficients[w]) for w in order)
        ]
        return " + ".join(parts).replace("+ -", "- ") or "0"


@dataclass(frozen=True)
class SeriesValue:
    """``log(exp(X) exp(Y))`` with a bound of what is left out.

    Args:
        value: Coordinates of the logarithm.
        remainder: Bound of the Euclidean norm of the error.
        kind: ``"proved"`` for vectors of fractions, whose sum is exact, and
            ``"bounded"`` for floats, where the rounding errors of the sum are covered
            by an allowance.

    References:
        [EQ-LIE-BCH-002], [REF-BLANES-CASAS-2004].

    """

    value: tuple[Any, ...]
    remainder: float
    kind: str


@dataclass(frozen=True)
class SplittingError:
    """How far a product of flows is from the flow of the sum.

    Args:
        order: The local error of the logarithm is of the order ``h^(order + 1)``.
        leading: The brackets with ``order + 1`` letters.
        generator: The whole logarithm. For exact numbers its first part is the sum that
            the method solves.

    References:
        [EQ-LIE-BCH-004], [REF-HAIRER-LUBICH-WANNER-2006].

    """

    order: int
    leading: LieSeries
    generator: LieSeries


# --------------------------------------------------------------------------
# Lyndon words and polynomials in letters that do not commute.


@lru_cache(maxsize=64)
@_source("REF-REUTENAUER-1993", where=None, relation="background")
def _lyndon_words(letters: str, longest: int) -> tuple[str, ...]:
    """Return all Lyndon words up to a length, by length and then by order.

    References:
        [REF-REUTENAUER-1993]. No numbered equation is evaluated.

    """
    count = len(letters)
    found: list[str] = []
    word = [-1]
    while word:
        word[-1] += 1
        found.append("".join(letters[i] for i in word))
        length = len(word)
        while len(word) < longest:
            word.append(word[-length])
        while word and word[-1] == count - 1:
            word.pop()
    place = {letter: i for i, letter in enumerate(letters)}
    return tuple(sorted(found, key=lambda w: (len(w), [place[c] for c in w])))


@cache
@_equation("EQ-LIE-BCH-001")
@_source("REF-REUTENAUER-1993", where=None, relation="background")
def _halves(word: str) -> tuple[str, str]:
    """Split a Lyndon word before its longest proper suffix that is a Lyndon word.

    The order of the letters is the order of their code points; the callers use letters
    that have been renamed accordingly.

    References:
        [EQ-LIE-BCH-001], [REF-REUTENAUER-1993].

    """
    for i in range(1, len(word)):
        tail = word[i:]
        if all(tail < tail[k:] for k in range(1, len(tail))):
            return word[:i], tail
    raise ValueError("a letter has no parts")  # pragma: no cover - never asked


@_equation("EQ-LIE-BCH-001")
def _written(word: str) -> str:
    """Return the bracket of a Lyndon word as text.

    References:
        [EQ-LIE-BCH-001]. No equation is evaluated.

    """
    if len(word) == 1:
        return word
    left, right = _halves(word)
    return f"[{_written(left)}, {_written(right)}]"


@cache
@_equation("EQ-LIE-BCH-001")
def _expanded(word: str) -> tuple[tuple[str, int], ...]:
    """Return the bracket of a Lyndon word as a polynomial in words.

    References:
        [EQ-LIE-BCH-001]. No other equation is evaluated.

    """
    if len(word) == 1:
        return ((word, 1),)
    left, right = (_expanded(part) for part in _halves(word))
    result: dict[str, int] = {}
    for (a, v), (b, w) in itertools.product(left, right):
        result[a + b] = result.get(a + b, 0) + v * w
        result[b + a] = result.get(b + a, 0) - v * w
    return tuple((k, v) for k, v in result.items() if v)


@_equation("EQ-LIE-BCH-001")
def _times(first: Words, second: Words, order: int) -> Words:
    """Return the product of two polynomials up to an order.

    References:
        [EQ-LIE-BCH-001]. No other equation is evaluated.

    """
    groups: dict[int, list[tuple[str, Any]]] = {}
    for word, value in second.items():
        groups.setdefault(len(word), []).append((word, value))
    result: Words = {}
    for a, v in first.items():
        for length, group in groups.items():
            if len(a) + length > order:
                continue
            for b, w in group:
                word = a + b
                result[word] = result.get(word, 0) + v * w
    return {k: v for k, v in result.items() if v}


@_equation("EQ-LIE-BCH-001")
def _exponential(letter: str, factor: Any, order: int) -> Words:
    """Return the series of ``exp(factor letter)``.

    References:
        [EQ-LIE-BCH-001]. No other equation is evaluated.

    """
    result: Words = {}
    value: Any = Fraction(1) if isinstance(factor, Fraction) else 1.0
    for k in range(order + 1):
        if k:
            value = value * factor / k
        result[letter * k] = value
    return result


@_equation("EQ-LIE-BCH-001")
def _logarithm(series: Words, order: int) -> Words:
    """Return the logarithm of a series that starts with one.

    References:
        [EQ-LIE-BCH-001]. No other equation is evaluated.

    """
    rest = {k: v for k, v in series.items() if k}
    # Horner's scheme for x - x^2/2 + x^3/3 - ...
    result: Words = {"": Fraction((-1) ** (order - 1), order)}
    for k in range(order - 1, 0, -1):
        result = _times(rest, result, order)
        result[""] = result.get("", _ZERO) + Fraction((-1) ** (k - 1), k)
    return _times(rest, result, order)


@_equation("EQ-LIE-BCH-001")
@_source("REF-REUTENAUER-1993", where=None, relation="background")
def _in_brackets(
    series: Words, letters: str, order: int, tolerance: float
) -> dict[str, Any]:
    """Write a polynomial that is a sum of brackets in the basis of Lyndon words.

    The expansion of the bracket of a Lyndon word starts with this word, and all other
    words are larger. So the smallest words are removed one after the other.

    References:
        [EQ-LIE-BCH-001], [REF-REUTENAUER-1993].

    """
    rest = dict(series)
    result: dict[str, Any] = {}
    for word in _lyndon_words(letters, order):
        value = rest.get(word, 0)
        if not value or abs(value) <= tolerance:
            continue
        result[word] = value
        for other, number in _expanded(word):
            rest[other] = rest.get(other, 0) - value * number
    return result


# --------------------------------------------------------------------------
# Series.


@_equation("EQ-LIE-BCH-001")
@_source("REF-CASAS-MURUA-2009", where=None, relation="background")
def product_series(factors: Sequence[tuple[str, Any]], order: int) -> LieSeries:
    """Return ``log(exp(c_1 L_1) exp(c_2 L_2) ...)`` as a series of brackets.

    Args:
        factors: Pairs of a letter and its number, from the left to the right.
        order: Largest number of letters in a bracket, at most 14.

    Returns:
        The series. The coefficients are fractions if all numbers are integers or
        fractions; otherwise they are floats, and those of the size of rounding errors
        are left out.

    Raises:
        ValueError: If an argument does not fit.

    References:
        [EQ-LIE-BCH-001], [REF-CASAS-MURUA-2009].

    """
    if not factors:
        raise ValueError("at least one factor is needed")
    if not 1 <= order <= _LARGEST_ORDER:
        raise ValueError(f"order must be between 1 and {_LARGEST_ORDER}")
    letters = "".join(dict.fromkeys(letter for letter, _ in factors))
    if any(len(letter) != 1 for letter, _ in factors):
        raise ValueError("a letter is a single character")
    finite_entries([number for _, number in factors], "the numbers of the letters")
    letters = "".join(sorted(letters))
    plain = all(isinstance(c, (int, Fraction)) for _, c in factors)
    product: Words = {"": Fraction(1)}
    for letter, number in factors:
        value = Fraction(number) if plain else float(number)
        product = _times(product, _exponential(letter, value, order), order)
    size = max(1.0, sum(abs(float(c)) for _, c in factors))
    tolerance = 0.0 if plain else 1e-13 * size**order
    logarithm = _logarithm(product, order)
    return LieSeries(letters, order, _in_brackets(logarithm, letters, order, tolerance))


@lru_cache(maxsize=_LARGEST_ORDER)
@_equation("EQ-LIE-BCH-001")
@_source("REF-CASAS-MURUA-2009", where=None, relation="background")
def baker_campbell_hausdorff(order: int) -> LieSeries:
    """Return ``log(exp(X) exp(Y))`` as a series of brackets of ``X`` and ``Y``.

    Args:
        order: Largest number of letters in a bracket, at most 14.

    References:
        [EQ-LIE-BCH-001], [REF-CASAS-MURUA-2009].

    """
    return product_series((("X", 1), ("Y", 1)), order)


@_equation("EQ-LIE-BCH-003")
@_source("REF-CASAS-MURUA-NADINIC-2012", where=None, relation="background")
def zassenhaus(order: int) -> tuple[LieSeries, ...]:
    """Return the exponents of ``exp(X + Y) = exp(X) exp(Y) exp(C_2) exp(C_3) ...``.

    Args:
        order: Number of letters in the last exponent.

    Returns:
        ``C_2, C_3, ...`` up to the order.

    Raises:
        ValueError: If the order is below two or above 14.

    References:
        [EQ-LIE-BCH-003], [REF-CASAS-MURUA-NADINIC-2012].

    """
    if not 2 <= order <= _LARGEST_ORDER:
        raise ValueError(f"order must be between 2 and {_LARGEST_ORDER}")
    # exp(-Y) exp(-X) exp(X + Y); its lowest part is the next exponent.
    total: Words = {"": Fraction(1)}
    layer: Words = {"": Fraction(1)}
    for k in range(1, order + 1):
        layer = _times(layer, {"X": Fraction(1, k), "Y": Fraction(1, k)}, order)
        total.update(layer)
    rest = _times(_exponential("X", Fraction(-1), order), total, order)
    rest = _times(_exponential("Y", Fraction(-1), order), rest, order)
    found = []
    for degree in range(2, order + 1):
        lowest = {w: v for w, v in rest.items() if len(w) == degree}
        found.append(LieSeries("XY", order, _in_brackets(lowest, "XY", degree, 0.0)))
        inverse: Words = {"": Fraction(1)}
        power: Words = {"": Fraction(1)}
        for k in range(1, order // degree + 1):
            step = {w: -v / k for w, v in lowest.items()}
            power = _times(power, step, order)
            for w, v in power.items():
                inverse[w] = inverse.get(w, _ZERO) + v
        rest = _times(inverse, rest, order)
    return tuple(found)


@_equation("EQ-LIE-BCH-004")
@_source("REF-HAIRER-LUBICH-WANNER-2006", where=None, relation="background")
def splitting_error(steps: Sequence[tuple[str, Any]], order: int = 6) -> SplittingError:
    """Return the order and the leading error of a product of flows.

    The method ``exp(h c_1 A) exp(h c_2 B) ...`` is meant to approximate
    ``exp(h (A + B))``. It solves a changed equation exactly; the difference consists of
    brackets.

    Args:
        steps: Pairs of a letter and its number, for example
            ``[("A", Fraction(1, 2)), ("B", 1), ("A", Fraction(1, 2))]``.
        order: Number of letters up to which the error is searched.

    Raises:
        ValueError: If the numbers of one letter do not sum to one, or if no error is
            found up to the given order.

    References:
        [EQ-LIE-BCH-004], [REF-HAIRER-LUBICH-WANNER-2006].

    """
    series = product_series(steps, order)
    for letter in series.letters:
        if abs(float(series.coefficients.get(letter, 0)) - 1.0) > 1e-12:
            raise ValueError(f"the numbers of {letter!r} do not sum to one")
    for degree in range(2, order + 1):
        leading = series.part(degree)
        if leading.coefficients:
            return SplittingError(degree - 1, leading, series)
    raise ValueError(f"no error was found up to brackets of {order} letters")


# --------------------------------------------------------------------------
# Values with bounds.


@lru_cache(maxsize=1)
@_equation("EQ-LIE-BCH-002")
@_source("REF-BLANES-CASAS-2004", where=None, relation="background")
def _majorant() -> tuple[Fraction, ...]:
    """Return the coefficients ``y_n`` of the majorant, starting with ``y_0 = 0``.

    They are rounded up to multiples of ``2^-80`` relative to their size, so that the
    fractions stay short.

    References:
        [EQ-LIE-BCH-002], [REF-BLANES-CASAS-2004].

    """
    count = _MAJORANT_TERMS
    bernoulli = _absolute_bernoulli(count)
    y = [_ZERO, Fraction(1)]
    powers: list[list[Fraction]] = []
    while len(y) <= count:
        n = len(y) - 1
        # powers[p][n]: coefficient n of y^(2p + 2).
        square = [
            sum((y[a] * y[k - a] for a in range(k + 1)), _ZERO) for k in range(n + 1)
        ]
        powers = [square]
        while len(powers) < n // 2:
            last = powers[-1]
            powers.append(
                [
                    sum((last[a] * square[k - a] for a in range(k + 1)), _ZERO)
                    for k in range(n + 1)
                ]
            )
        total = y[n] / 2
        for p, power in enumerate(powers):
            total += bernoulli[p] * power[n]
        value = total / (n + 1)
        unit = Fraction(2) ** (math.frexp(float(value))[1] - 80)
        y.append(math.ceil(value / unit) * unit)
    return tuple(y)


@_equation("EQ-LIE-BCH-002")
def _absolute_bernoulli(count: int) -> list[Fraction]:
    """Return ``|B_(2p)| / (2p)!`` for ``p = 1, 2, ...``.

    They follow from ``(u/2) cot(u/2) = 1 - sum_p |B_(2p)| u^(2p) / (2p)!``.

    References:
        [EQ-LIE-BCH-002]. No other equation is evaluated.

    """
    half = count // 2 + 1
    sine = [
        Fraction((-1) ** p, 4**p * math.factorial(2 * p + 1)) for p in range(half + 1)
    ]
    cosine = [
        Fraction((-1) ** p, 4**p * math.factorial(2 * p)) for p in range(half + 1)
    ]
    quotient: list[Fraction] = []
    for p in range(half + 1):
        value = cosine[p] - sum((quotient[a] * sine[p - a] for a in range(p)), _ZERO)
        quotient.append(value)
    return [-v for v in quotient[1:]]


@_equation("EQ-LIE-BCH-002")
def bracket_bound(algebra: LieAlgebra) -> float:
    """Return a proved ``m`` with ``|[x, y]| <= m |x| |y|`` for Euclidean norms.

    ``m^2`` is the largest eigenvalue of ``G_kl = sum_(i<j) c_ij^k c_ij^l``, rounded up
    and checked with fractions.

    References:
        [EQ-LIE-BCH-002]. No other equation is evaluated.

    """
    n = algebra.dimension
    gram = [[_ZERO] * n for _ in range(n)]
    for row in algebra.table.values():
        for (k, v), (m, w) in itertools.product(row.items(), repeat=2):
            gram[k][m] += v * w
    vector = [1.0 + 0.1 * i for i in range(n)]
    numbers = [[float(v) for v in row] for row in gram]
    value = 0.0
    for _ in range(200):
        image = [
            sum(a * b for a, b in zip(row, vector, strict=True)) for row in numbers
        ]
        value = math.sqrt(sum(v * v for v in image))
        if not value:
            return 0.0
        vector = [v / value for v in image]
    ceiling = max(sum((abs(v) for v in row), _ZERO) for row in gram)
    trials = [Fraction(value).limit_denominator(1000)]
    trials += [Fraction(value * (1.0 + margin)) for margin in (1e-12, 1e-9, 1e-6)]
    for trial in trials:
        shifted = [
            [(trial if i == j else _ZERO) - v for j, v in enumerate(row)]
            for i, row in enumerate(gram)
        ]
        if not form_signature(shifted)[1]:
            return _root_up(trial)
    return _root_up(ceiling)


@_equation("EQ-LIE-BCH-002")
def _root_up(value: Fraction) -> float:
    """Return a float that is not below the square root.

    References:
        [EQ-LIE-BCH-002]. No other equation is evaluated.

    """
    root = math.sqrt(value)
    while Fraction(root) ** 2 < value:
        root = math.nextafter(root, math.inf)
    return root


@_equation("EQ-LIE-BCH-002")
@_source("REF-BLANES-CASAS-2004", where=None, relation="background")
def _rest_bound(size: Fraction, order: int) -> Fraction:
    """Return a bound of ``sum_(n > order) y_n size^n``.

    References:
        [EQ-LIE-BCH-002], [REF-BLANES-CASAS-2004].

    """
    coefficients = _majorant()
    best: Fraction | None = None
    head = sum(
        (coefficients[n] * size**n for n in range(order + 1, len(coefficients))), _ZERO
    )
    for radius, value in _MAJORANT_VALUES:
        ratio = size / Fraction(radius)
        if ratio >= 1:
            continue
        tail = Fraction(value) * ratio ** len(coefficients) / (1 - ratio)
        if best is None or tail < best:
            best = tail
    if best is None:
        raise ValueError(
            "the vectors are too long for the series; halve them and double the result"
        )
    return head + best


@_equation("EQ-LIE-BCH-002")
def _length_up(vector: Sequence[Any]) -> Fraction:
    """Return a bound of the Euclidean length from above.

    References:
        [EQ-LIE-BCH-002]. No other equation is evaluated.

    """
    square = sum((Fraction(v) ** 2 for v in vector), _ZERO)
    if not square:
        return _ZERO
    # Scale first, so that very short vectors keep their size.
    shift = (square.numerator.bit_length() - square.denominator.bit_length()) // 2
    scale = Fraction(2) ** shift
    return Fraction(_root_up(square / scale**2)) * scale


@_equation("EQ-LIE-BCH-001")
@_equation("EQ-LIE-BCH-002")
@_source("REF-BLANES-CASAS-2004", where=None, relation="background")
def logarithm_of_product(
    x: Sequence[Any],
    y: Sequence[Any],
    algebra: LieAlgebra,
    *,
    order: int = 8,
    bound: float | None = None,
) -> SeriesValue:
    """Return ``log(exp(x) exp(y))`` with a bound of the part that is left out.

    Args:
        x: Coordinates of the first vector.
        y: Coordinates of the second vector.
        algebra: The algebra with its brackets.
        order: Largest number of vectors in a bracket.
        bound: A known ``m`` with ``|[x, y]| <= m |x| |y|``; computed if it is missing.

    Returns:
        The value and the bound.

    Raises:
        ValueError: If ``m (|x| + |y|)`` is too large for the bound.

    References:
        [EQ-LIE-BCH-001], [EQ-LIE-BCH-002], [REF-BLANES-CASAS-2004].

    """
    if len(x) != algebra.dimension or len(y) != algebra.dimension:
        raise ValueError("a vector has the wrong number of coordinates")
    finite_entries((*x, *y), "a vector")
    limit = bracket_bound(algebra) if bound is None else bound
    if not (math.isfinite(limit) and limit >= 0.0):
        raise ValueError("bound must be finite and not negative")
    series = baker_campbell_hausdorff(order)
    value = series.evaluate({"X": x, "Y": y}, algebra.bracket)
    size = _length_up(x) + _length_up(y)
    exact = all(isinstance(v, (int, Fraction)) for v in (*x, *y))
    if not limit:
        rest = _ZERO
    else:
        rest = _rest_bound(size * Fraction(limit), order) / Fraction(limit)
    remainder = _float_up(rest)
    if not exact:
        # Every number of the sum has gone through a few operations per letter.
        allowance = 4.0 * algebra.dimension * order * 2.0**-52
        remainder += allowance * float(size) * (1.0 + 2.0 * limit * float(size))
    return SeriesValue(value, remainder, "proved" if exact else "bounded")


@_equation("EQ-LIE-BCH-002")
def _float_up(value: Fraction) -> float:
    """Return a float that is not below a fraction.

    References:
        [EQ-LIE-BCH-002]. No other equation is evaluated.

    """
    result = float(value)
    return math.nextafter(result, math.inf) if Fraction(result) < value else result


@_equation("EQ-LIE-BCH-001")
@_source("REF-REUTENAUER-1993", where=None, relation="background")
def group_law(
    algebra: LieAlgebra, x: Sequence[Any], y: Sequence[Any]
) -> tuple[Any, ...]:
    """Return ``log(exp(x) exp(y))`` in a nilpotent algebra, where the series ends.

    Raises:
        ValueError: If the algebra is not nilpotent or its class is above 14.

    References:
        [EQ-LIE-BCH-001], [REF-REUTENAUER-1993].

    """
    steps = algebra.nilpotency_class
    if steps is None:
        raise ValueError("the series ends only in nilpotent algebras")
    if steps > _LARGEST_ORDER:
        raise ValueError(f"the algebra has a class above {_LARGEST_ORDER}")
    finite_entries((*x, *y), "a vector")
    return baker_campbell_hausdorff(steps).evaluate({"X": x, "Y": y}, algebra.bracket)
