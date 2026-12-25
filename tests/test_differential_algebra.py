"""Tests of the differential algebra: truncated power series and Taylor maps.

Every expected value comes from a source that does not import the code under
test: exact ``fractions.Fraction`` polynomial arithmetic of the module
``structure_oracles``, closed forms derived by hand (binomial and geometric
expansions, hand-differentiated polynomials), arbitrary-precision derivatives
of ``mpmath``, and the independently written forward automatic differentiation
of the library. Ring operations are compared coefficient by coefficient with
``==`` on exact rationals; only the elementary functions are compared with a
tolerance, against 40-digit reference derivatives.

The same program text is run on truncated series and on a small wrapper that
forwards the arithmetic operators to the oracle, so that a defect in the
series arithmetic shows up as a difference between two polynomials.
"""

from __future__ import annotations

import itertools
import math
import operator
import time
import unittest
from collections.abc import Callable, Sequence
from fractions import Fraction
from functools import cache
from typing import Any

import structure_oracles as so

from uncertis.numerics import (
    AutodiffUnsupportedError,
    NonDifferentiableError,
    admath,
    gradient,
    hessian,
    jacobian,
)
from uncertis.numerics.differential_algebra import (
    MonomialBasis,
    SeriesSizeError,
    TaylorMap,
    TruncatedSeries,
    coefficient_count,
    monomial_basis,
    product_term_count,
    series_variables,
    taylor_expand,
)
from uncertis.uq.surrogates import multi_indices

try:
    import mpmath
except ImportError as error:  # the high-precision references need mpmath
    raise unittest.SkipTest("mpmath is not installed") from error

F = Fraction


# ---------------------------------------------------------------------------
# References and helpers
# ---------------------------------------------------------------------------


class OraclePoly:
    """A truncated oracle polynomial that offers the operators of a number."""

    def __init__(self, dimension: int, order: int, poly: so.Poly) -> None:
        """Store the dimension, the truncation order and the polynomial."""
        self.dimension = dimension
        self.order = order
        self.poly = so.poly_clean(poly)

    def _coerce(self, other: Any) -> so.Poly:
        """Return the polynomial of an operand (a constant or another one)."""
        if isinstance(other, OraclePoly):
            return other.poly
        return so.poly_const(self.dimension, other)

    def _new(self, poly: so.Poly) -> OraclePoly:
        """Wrap a polynomial with the dimension and order of ``self``."""
        return OraclePoly(self.dimension, self.order, poly)

    def __add__(self, other: Any) -> OraclePoly:
        """Return the sum."""
        return self._new(so.poly_add(self.poly, self._coerce(other)))

    __radd__ = __add__

    def __sub__(self, other: Any) -> OraclePoly:
        """Return the difference."""
        return self._new(so.poly_sub(self.poly, self._coerce(other)))

    def __rsub__(self, other: Any) -> OraclePoly:
        """Return the reflected difference."""
        return self._new(so.poly_sub(self._coerce(other), self.poly))

    def __mul__(self, other: Any) -> OraclePoly:
        """Return the truncated product."""
        return self._new(so.poly_mul(self.poly, self._coerce(other), self.order))

    __rmul__ = __mul__

    def __neg__(self) -> OraclePoly:
        """Return the negation."""
        return self._new(so.poly_scale(self.poly, -1))

    def __pos__(self) -> OraclePoly:
        """Return the polynomial itself."""
        return self

    def __truediv__(self, other: Any) -> OraclePoly:
        """Return the truncated quotient."""
        if isinstance(other, OraclePoly):
            return self._new(so.poly_div(self.poly, other.poly, self.order))
        return self._new(so.poly_scale(self.poly, 1 / Fraction(other)))

    def __rtruediv__(self, other: Any) -> OraclePoly:
        """Return the reflected truncated quotient."""
        return self._new(so.poly_div(self._coerce(other), self.poly, self.order))

    def __pow__(self, exponent: int) -> OraclePoly:
        """Return an integer power, negative ones through the inverse."""
        power = so.poly_pow(
            self.poly, abs(exponent), self.order, dimension=self.dimension
        )
        if exponent < 0:
            power = so.poly_inverse(power, self.order)
        return self._new(power)


def oracle_variables(center: Sequence[Any], order: int) -> tuple[OraclePoly, ...]:
    """Return the oracle polynomials ``center_i + dx_i``."""
    d = len(center)
    return tuple(
        OraclePoly(
            d,
            order,
            {k: v for k, v in so.poly_var(d, i, c).items() if sum(k) <= order},
        )
        for i, c in enumerate(center)
    )


def exact_variables(
    center: Sequence[Any], order: int, **options: Any
) -> tuple[TruncatedSeries, ...]:
    """Return the exact series variables of an expansion point."""
    return series_variables(center, order, exact=True, **options)


def as_tuple(value: Any) -> tuple[Any, ...]:
    """Return a program result as a tuple of components."""
    return tuple(value) if isinstance(value, tuple | list) else (value,)


def in_box(alpha: Sequence[int], caps: Sequence[int] | None) -> bool:
    """Return whether a multi-index lies in a box of largest exponents."""
    return caps is None or all(a <= c for a, c in zip(alpha, caps, strict=True))


def graded_in_box(
    dimension: int, order: int, caps: Sequence[int] | None
) -> list[tuple[int, ...]]:
    """Return the graded multi-indices that lie in a box."""
    return [a for a in so.graded_exponents(dimension, order) if in_box(a, caps)]


def close(got: float, reference: float, tolerance: float = 1e-10) -> bool:
    """Return whether two numbers agree to a tolerance scaled by ``max(1, |r|)``."""
    return abs(got - reference) <= tolerance * max(1.0, abs(reference))


def mp_taylor_table(
    function: Callable[..., Any], center: Sequence[float], order: int
) -> dict[tuple[int, ...], float]:
    """Return the Taylor coefficients of a function from 40-digit derivatives."""
    with mpmath.workdps(40):
        point = tuple(mpmath.mpf(c) for c in center)
        table = {}
        for alpha in so.graded_exponents(len(center), order):
            derivative = mpmath.diff(function, point, alpha)
            table[alpha] = float(derivative / math.prod(map(math.factorial, alpha)))
    return table


class SeriesCase(unittest.TestCase):
    """Base class with the comparison of a series to an oracle polynomial."""

    def assert_matches_oracle(
        self, series: TruncatedSeries, oracle: OraclePoly, label: str = ""
    ) -> None:
        """Check an exact series against an oracle polynomial, term by term."""
        order = oracle.order
        d = oracle.dimension
        self.assertTrue(series.exact, label)
        self.assertEqual(series.order, order, label)
        self.assertEqual(series.dimension, d, label)
        stored = series.coefficients()
        self.assertEqual(stored, oracle.poly, label)
        for key, value in stored.items():
            self.assertLessEqual(sum(key), order, f"{label} stored {key}")
            self.assertIsInstance(value, Fraction, label)
            self.assertNotEqual(value, 0, label)
        expected_dense = tuple(
            oracle.poly.get(alpha, 0) for alpha in so.graded_exponents(d, order)
        )
        self.assertEqual(series.dense_coefficients(), expected_dense, label)
        self.assertEqual(series.stored_terms, len(oracle.poly), label)

    def assert_results_match(
        self, series_result: Any, oracle_result: Any, label: str = ""
    ) -> None:
        """Check every component of a program result against the oracle."""
        got, want = as_tuple(series_result), as_tuple(oracle_result)
        self.assertEqual(len(got), len(want), label)
        for k, (s, o) in enumerate(zip(got, want, strict=True)):
            self.assert_matches_oracle(s, o, f"{label} component {k}")


# Programs written once for any number type with the operators of a field.


def program_sum(v: Sequence[Any]) -> Any:
    """Return a linear and quadratic mixture with scalars on both sides."""
    total = 0
    for i, x in enumerate(v):
        total = total + (i + 2) * x - 5 + x * 7 - F(i + 1, i + 3) * x * x
    return total


def program_difference(v: Sequence[Any]) -> Any:
    """Return nested differences of series and scalars."""
    x, z = v[0], v[-1]
    return (x - z) - (3 - x * z) + (z - 2) - (x - F(1, 2)) * (z + 4)


def scalar_base(v: Sequence[Any]) -> Any:
    """Return a series with a nonzero constant term at every test centre."""
    return v[0] * v[-1] - 2 * v[0] + 3 * v[-1] * v[-1] + 5


def program_scalar_forms(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return a series combined with scalars on the left and on the right."""
    s = scalar_base(v)
    return (
        2 + s,
        s + 2,
        2 - s,
        s - 2,
        3 * s,
        s * 3,
        F(1, 3) * s,
        s * F(5, 7),
        s / 4,
        s / F(2, 5),
        1 / s,
        F(5, 7) / s,
        -s,
        +s,
        s + F(1, 3),
        F(1, 3) - s,
    )


def program_product(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return products of series with different constant terms."""
    x, z = v[0], v[-1]
    return (
        x * z,
        (x + 2) * (z - 3),
        (x + 2) * (z - 3) * (1 + x * x),
        (x * z + x) * (z * z - x * z + 1) * (x + z),
    )


def program_powers(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return integer powers, including 0 and negative ones."""
    s = 1 + v[0] + 2 * v[-1] * v[-1]
    return (
        s**0,
        s**1,
        s**2,
        s**3,
        s**5,
        s**-1,
        s**-2,
        s**-3,
        v[0] ** 4,
        v[0] ** 0,
    )


def program_quotients(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return quotients of series by series."""
    x, z = v[0], v[-1]
    q = 2 + x - z * z
    return ((x * z + 1) / q, x / q, q / (x * z + 3), (q * q) / q)


def program_composite(v: Sequence[Any]) -> Any:
    """Return a rational function of every variable, with powers and products."""
    d = len(v)
    x, y, z = v[0], v[d // 2], v[-1]
    return (
        (x * y * z - x + 2) / (1 + y * y + z)
        + (x + y - z) ** 5 / 7
        - z / (x * x + 1) * y**3
        + (1 + x * z) ** -3
    )


CENTRES = {
    1: [(F(2, 3),), (F(-3, 2),)],
    2: [(F(1, 3), F(-2, 5)), (F(-1, 2), F(3, 4))],
    3: [(F(1, 2), F(-1, 3), F(1, 4)), (F(-2, 3), F(1, 5), F(-1, 7))],
}
ORDERS = {1: range(0, 7), 2: range(0, 7), 3: range(0, 6)}


def program_cases() -> list[tuple[int, tuple[Fraction, ...], int]]:
    """Return every (dimension, centre, order) of the program sweeps."""
    return [
        (d, centre, order)
        for d in (1, 2, 3)
        for centre in CENTRES[d]
        for order in ORDERS[d]
    ]


# ---------------------------------------------------------------------------
# 1. Monomial bases
# ---------------------------------------------------------------------------


class TestMonomialBasis(unittest.TestCase):
    """The ordered monomials, their counts, positions and product rows."""

    def test_counts_equal_binomial_and_oracle(self) -> None:
        """Check ``C(d + p, p)`` for the count function, the basis and the oracle."""
        for d in range(1, 7):
            for p in range(0, 9):
                with self.subTest(dimension=d, order=p):
                    expected = math.comb(d + p, p)
                    self.assertEqual(coefficient_count(d, p), expected)
                    self.assertEqual(so.monomial_count(d, p), expected)
                    basis = monomial_basis(d, p)
                    self.assertEqual(basis.size, expected)
                    self.assertEqual(len(basis.exponents), expected)

    def test_exponents_equal_graded_oracle_and_multi_indices(self) -> None:
        """Check the documented order: total degree, first exponent decreasing."""
        pairs = [(1, 0), (1, 5), (2, 0), (2, 4), (3, 3), (3, 5), (4, 4), (5, 3), (6, 3)]
        for d, p in pairs:
            with self.subTest(dimension=d, order=p):
                basis = monomial_basis(d, p)
                self.assertEqual(basis.exponents, tuple(so.graded_exponents(d, p)))
                self.assertEqual(basis.exponents, multi_indices(d, p))
                self.assertEqual(basis.exponents[0], (0,) * d)
        self.assertEqual(
            monomial_basis(2, 2).exponents,
            ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)),
        )

    def test_degrees_and_offsets(self) -> None:
        """Check the degree of each monomial and the first position of each degree."""
        for d, p in [(1, 4), (2, 5), (3, 4), (4, 3)]:
            with self.subTest(dimension=d, order=p):
                basis = monomial_basis(d, p)
                self.assertEqual(basis.degrees, tuple(map(sum, basis.exponents)))
                offsets = basis.degree_offsets
                self.assertEqual(len(offsets), p + 2)
                for k in range(p + 2):
                    self.assertEqual(
                        offsets[k], so.monomial_count(d, k - 1) if k else 0
                    )
                for position, degree in enumerate(basis.degrees):
                    self.assertTrue(offsets[degree] <= position < offsets[degree + 1])

    def test_position_inverts_exponents(self) -> None:
        """Check that ``position`` inverts ``exponents`` and refuses other indices."""
        basis = monomial_basis(3, 5)
        for k, alpha in enumerate(basis.exponents):
            self.assertEqual(basis.position(alpha), k)
            self.assertEqual(basis.position(list(alpha)), k)
            self.assertTrue(basis.contains(alpha))
        self.assertFalse(basis.contains((3, 3, 0)))
        self.assertFalse(basis.contains((6, 0, 0)))
        with self.assertRaises(ValueError):
            basis.position((3, 3, 0))
        with self.assertRaises(ValueError):
            basis.position((1, 1))
        with self.assertRaises(ValueError):
            basis.position((1, -1, 0))
        with self.assertRaises(TypeError):
            basis.position((1.0, 0, 0))
        with self.assertRaises(TypeError):
            basis.position("100")

    def test_boxes_cap_the_exponents(self) -> None:
        """Check that ``max_degrees`` removes exactly the monomials beyond the box."""
        cases = [
            ((2, 1, 3), 4),
            ((1, 1, 1, 1), 4),
            ((5, 1), 3),
            ((0, 2), 3),
            ((3, 3), 3),
            ((1, 4, 1), 6),
        ]
        for caps, p in cases:
            d = len(caps)
            with self.subTest(caps=caps, order=p):
                basis = monomial_basis(d, p, caps)
                clipped = tuple(min(c, p) for c in caps)
                expected = graded_in_box(d, p, clipped)
                self.assertEqual(basis.exponents, tuple(expected))
                self.assertEqual(basis.size, len(expected))
                if all(c == p for c in clipped):
                    self.assertIsNone(basis.max_degrees)
                    self.assertEqual(basis, monomial_basis(d, p))
                else:
                    self.assertEqual(basis.max_degrees, clipped)
                    self.assertNotEqual(basis, monomial_basis(d, p))
                for k, alpha in enumerate(basis.exponents):
                    self.assertEqual(basis.position(alpha), k)
        with self.assertRaises(ValueError):
            monomial_basis(2, 3, (1,))
        with self.assertRaises(ValueError):
            monomial_basis(2, 3, (1, -1))
        with self.assertRaises(TypeError):
            monomial_basis(2, 3, "11")

    def test_box_of_binary_exponents_counts_without_enumeration(self) -> None:
        """Check a box of 0/1 exponents against brute force, and a refused one."""
        basis = monomial_basis(10, 10, (1,) * 10)
        brute = sorted(
            itertools.product((0, 1), repeat=10),
            key=lambda e: (sum(e), tuple(-a for a in e)),
        )
        self.assertEqual(basis.size, 1024)
        self.assertEqual(basis.exponents, tuple(brute))
        with self.assertRaises(SeriesSizeError):
            monomial_basis(30, 30, (1,) * 30)

    def test_product_term_count_equals_pair_enumeration(self) -> None:
        """Check ``C(2d + p, p)`` against the number of admissible monomial pairs."""
        for d, p in [(1, 0), (1, 5), (2, 3), (2, 4), (3, 3), (3, 4), (4, 2)]:
            with self.subTest(dimension=d, order=p):
                exps = so.graded_exponents(d, p)
                pairs = sum(1 for a in exps for b in exps if sum(a) + sum(b) <= p)
                self.assertEqual(product_term_count(d, p), pairs)
                self.assertEqual(product_term_count(d, p), math.comb(2 * d + p, p))

    def test_product_rows_give_the_position_of_the_product(self) -> None:
        """Check each product row against positions of exponent sums."""
        for d, p in [(1, 4), (2, 4), (3, 3)]:
            basis = monomial_basis(d, p)
            for i, a in enumerate(basis.exponents):
                row = basis.product_row(i)
                self.assertEqual(len(row), so.monomial_count(d, p - sum(a)))
                for j, b in enumerate(basis.exponents[: len(row)]):
                    total = tuple(x + y for x, y in zip(a, b, strict=True))
                    self.assertEqual(row[j], basis.position(total))
                for b in basis.exponents[len(row) :]:
                    self.assertGreater(sum(a) + sum(b), p)

    def test_product_rows_in_a_box_mark_products_outside(self) -> None:
        """Check that a box row holds -1 exactly where the product leaves the box."""
        basis = monomial_basis(2, 4, (1, 2))
        for i, a in enumerate(basis.exponents):
            row = basis.product_row(i)
            for j, b in enumerate(basis.exponents[: len(row)]):
                total = tuple(x + y for x, y in zip(a, b, strict=True))
                if basis.contains(total):
                    self.assertEqual(row[j], basis.position(total))
                else:
                    self.assertEqual(row[j], -1)

    def test_meet_lowered_equality_and_cache(self) -> None:
        """Check the common basis, the lowered basis, equality, hashing and sharing."""
        self.assertEqual(
            monomial_basis(2, 5).meet(monomial_basis(2, 3)), monomial_basis(2, 3)
        )
        self.assertEqual(
            monomial_basis(2, 3).meet(monomial_basis(2, 5)), monomial_basis(2, 3)
        )
        boxed = monomial_basis(2, 5, (2, 5))
        self.assertEqual(boxed.meet(monomial_basis(2, 3)), monomial_basis(2, 3, (2, 3)))
        with self.assertRaises(ValueError):
            monomial_basis(2, 3).meet(monomial_basis(3, 3))
        self.assertEqual(monomial_basis(3, 4).lowered(), monomial_basis(3, 3))
        self.assertEqual(
            monomial_basis(2, 4, (1, 3)).lowered(), monomial_basis(2, 3, (1, 3))
        )
        with self.assertRaises(ValueError):
            monomial_basis(2, 0).lowered()
        self.assertIs(monomial_basis(3, 4), monomial_basis(3, 4))
        self.assertEqual(MonomialBasis(3, 4), monomial_basis(3, 4))
        self.assertEqual(hash(MonomialBasis(3, 4)), hash(monomial_basis(3, 4)))
        self.assertNotEqual(monomial_basis(3, 4), monomial_basis(3, 5))
        self.assertNotEqual(monomial_basis(3, 4), monomial_basis(2, 4))

    def test_size_guard_refuses_before_allocating(self) -> None:
        """Check that a huge basis is refused at once, with the count in the message."""
        for d, p in [(50, 50), (200, 200), (1000, 3)]:
            with self.subTest(dimension=d, order=p):
                started = time.perf_counter()
                with self.assertRaises(SeriesSizeError) as caught:
                    MonomialBasis(d, p)
                with self.assertRaises(SeriesSizeError):
                    monomial_basis(d, p)
                with self.assertRaises(SeriesSizeError):
                    series_variables([0.0] * d, p)
                self.assertLess(time.perf_counter() - started, 5.0)
                self.assertIn(str(math.comb(d + p, p)), str(caught.exception))
        self.assertTrue(issubclass(SeriesSizeError, ValueError))

    def test_size_limit_is_inclusive(self) -> None:
        """Check that a basis of exactly ``max_coefficients`` monomials is allowed."""
        self.assertEqual(MonomialBasis(3, 4, max_coefficients=35).size, 35)
        with self.assertRaises(SeriesSizeError):
            MonomialBasis(3, 4, max_coefficients=34)
        with self.assertRaises(SeriesSizeError):
            series_variables([0.0] * 3, 4, max_coefficients=34)
        self.assertEqual(len(series_variables([0.0] * 3, 4, max_coefficients=35)), 3)

    def test_argument_validation(self) -> None:
        """Check the refusal of bad dimensions, orders and types."""
        for call in (
            lambda: monomial_basis(0, 3),
            lambda: monomial_basis(2, -1),
            lambda: coefficient_count(0, 1),
            lambda: product_term_count(2, -1),
        ):
            with self.assertRaises(ValueError):
                call()
        for call in (
            lambda: MonomialBasis(True, 3),
            lambda: MonomialBasis(2, 2.0),
            lambda: coefficient_count(2.0, 1),
            lambda: product_term_count("2", 1),
        ):
            with self.assertRaises(TypeError):
                call()

    def test_cached_constructor_still_validates_types(self) -> None:
        """Check that a cached basis is not returned for a ``float`` or ``bool``."""
        monomial_basis(2, 2)
        monomial_basis(1, 3)
        for call in (
            lambda: monomial_basis(2, 2.0),
            lambda: monomial_basis(2.0, 2),
            lambda: monomial_basis(True, 3),
        ):
            with self.assertRaises(TypeError):
                call()


# ---------------------------------------------------------------------------
# 2. Normalisation of the stored coefficients
# ---------------------------------------------------------------------------


class TestNormalisation(SeriesCase):
    """Stored numbers are Taylor coefficients; derivatives carry ``alpha!``."""

    CENTRE = (F(2, 3), F(-3, 5))

    def monomial_series(self, order: int) -> TruncatedSeries:
        """Return ``x^3 y^2`` expanded exactly around the centre."""
        x, y = exact_variables(self.CENTRE, order)
        return x**3 * y**2

    def test_taylor_coefficients_of_a_monomial_by_the_binomial_theorem(self) -> None:
        """Check ``(a + u)^3 (b + v)^2`` against ``C(3,i) a^(3-i) C(2,j) b^(2-j)``."""
        a, b = self.CENTRE
        series = self.monomial_series(5)
        for i in range(0, 4):
            for j in range(0, 3):
                with self.subTest(alpha=(i, j)):
                    expected = (
                        math.comb(3, i) * a ** (3 - i) * math.comb(2, j) * b ** (2 - j)
                    )
                    self.assertEqual(series.taylor_coefficient((i, j)), expected)
        self.assertEqual(series.taylor_coefficient((3, 2)), 1)
        self.assertEqual(series.taylor_coefficient((4, 0)), 0)
        self.assertEqual(series.taylor_coefficient((2, 1)), 6 * a * b)

    def test_partial_derivatives_carry_the_factorials(self) -> None:
        """Check hand-derived raw derivatives, including repeated indices."""
        a, b = self.CENTRE
        series = self.monomial_series(5)
        hand = {
            (3, 2): F(12),
            (2, 1): 12 * a * b,
            (3, 0): 6 * b**2,
            (1, 2): 6 * a**2,
            (0, 2): 2 * a**3,
            (2, 2): 12 * a,
            (1, 0): 3 * a**2 * b**2,
            (0, 1): 2 * a**3 * b,
            (4, 0): F(0),
            (0, 0): a**3 * b**2,
        }
        for alpha, value in hand.items():
            with self.subTest(alpha=alpha):
                self.assertEqual(series.partial_derivative(alpha), value)

    def test_factorial_relation_against_the_oracle_for_every_index(self) -> None:
        """Check ``coefficient * alpha! == partial_derivative == raw_partial``."""
        for d, centre in [(2, self.CENTRE), (3, (F(1, 2), F(-1, 3), F(2, 7)))]:
            order = 6
            program = program_composite if d == 3 else program_quotients
            series = as_tuple(program(exact_variables(centre, order)))[0]
            oracle = as_tuple(program(oracle_variables(centre, order)))[0]
            for alpha in so.graded_exponents(d, order):
                with self.subTest(dimension=d, alpha=alpha):
                    factor = math.prod(math.factorial(a) for a in alpha)
                    coefficient = series.taylor_coefficient(alpha)
                    self.assertEqual(
                        coefficient * factor, series.partial_derivative(alpha)
                    )
                    self.assertEqual(
                        series.partial_derivative(alpha),
                        so.raw_partial(oracle.poly, alpha),
                    )
                    self.assertEqual(coefficient, oracle.poly.get(alpha, 0))

    def test_partial_derivatives_match_mpmath(self) -> None:
        """Check raw mixed derivatives of a float series against 40-digit ones."""
        centre = (0.35, -0.6)
        x, y = series_variables(centre, 5)
        series = admath.exp(x * y) * admath.sin(x + 2 * y)
        with mpmath.workdps(40):
            point = tuple(mpmath.mpf(c) for c in centre)
            for alpha in [(2, 1), (3, 0), (1, 3), (2, 2), (0, 4), (4, 1), (1, 1)]:
                with self.subTest(alpha=alpha):
                    reference = mpmath.diff(
                        lambda u, v: mpmath.exp(u * v) * mpmath.sin(u + 2 * v),
                        point,
                        alpha,
                    )
                    self.assertTrue(
                        close(series.partial_derivative(alpha), float(reference))
                    )

    def test_coefficients_outside_the_truncation_are_unknown_not_zero(self) -> None:
        """Check that a monomial above the order raises instead of returning zero."""
        series = self.monomial_series(3)
        with self.assertRaises(ValueError):
            series.taylor_coefficient((3, 1))
        with self.assertRaises(ValueError):
            series.partial_derivative((0, 4))
        x, y = exact_variables(self.CENTRE, 0)
        with self.assertRaises(ValueError):
            (x * y).gradient()
        with self.assertRaises(ValueError):
            (x * y).taylor_coefficient((1, 0))

    def test_constructor_and_variables(self) -> None:
        """Check constants, variables, the coefficient constructor and its refusals."""
        basis = monomial_basis(2, 3)
        c = TruncatedSeries.constant(basis, F(3, 7), exact=True)
        self.assertEqual(c.coefficients(), {(0, 0): F(3, 7)})
        v = TruncatedSeries.variable(basis, 1, F(1, 4), exact=True)
        self.assertEqual(v.coefficients(), {(0, 0): F(1, 4), (0, 1): 1})
        boxed = monomial_basis(2, 3, (0, 3))
        self.assertEqual(
            TruncatedSeries.variable(boxed, 0, F(1, 4), exact=True).coefficients(),
            {(0, 0): F(1, 4)},
        )
        s = TruncatedSeries(basis, {(1, 2): F(5, 3), (0, 0): 0.5}, exact=True)
        self.assertEqual(s.coefficients(), {(0, 0): F(1, 2), (1, 2): F(5, 3)})
        self.assertEqual(
            TruncatedSeries(basis, {(1, 0): 0.1}, exact=True).taylor_coefficient(
                (1, 0)
            ),
            Fraction(0.1),
        )
        self.assertEqual(
            TruncatedSeries(basis, {(1, 0): 0}, exact=True).stored_terms, 0
        )
        with self.assertRaises(ValueError):
            TruncatedSeries(basis, {(2, 2): 1})
        with self.assertRaises(ValueError):
            TruncatedSeries(basis, {(1, 0): float("nan")})
        with self.assertRaises(ValueError):
            TruncatedSeries.variable(basis, 2)
        with self.assertRaises(TypeError):
            TruncatedSeries(basis, {(1, 0): "1"})
        with self.assertRaises(TypeError):
            TruncatedSeries("basis")


# ---------------------------------------------------------------------------
# 3. Ring operations in exact arithmetic
# ---------------------------------------------------------------------------


class TestExactRing(SeriesCase):
    """Ring operations equal the oracle coefficient by coefficient."""

    def run_program(
        self,
        program: Callable[[Sequence[Any]], Any],
        dimensions: Sequence[int] = (1, 2, 3),
    ) -> None:
        """Compare a program on exact series and on oracle polynomials."""
        for d, centre, order in program_cases():
            if d not in dimensions:
                continue
            with self.subTest(program=program.__name__, centre=centre, order=order):
                got = program(exact_variables(centre, order))
                want = program(oracle_variables(centre, order))
                self.assert_results_match(got, want)

    def test_sums_and_scalar_multiples(self) -> None:
        """Check sums with scalars and multiples with scalars on both sides."""
        self.run_program(program_sum)

    def test_differences(self) -> None:
        """Check differences of series and of series with scalars on both sides."""
        self.run_program(program_difference)

    def test_scalar_operands_on_both_sides(self) -> None:
        """Check ``2 + s, s + 2, 2 - s, 3 * s, s / 4, 1 / s`` and negation."""
        self.run_program(program_scalar_forms)

    def test_products(self) -> None:
        """Check products of series with different constant terms."""
        self.run_program(program_product)

    def test_integer_powers_including_zero_and_negative(self) -> None:
        """Check powers 0, 1, 2, 3, 5, -1, -2, -3 against the oracle."""
        self.run_program(program_powers)

    def test_quotients(self) -> None:
        """Check series divided by series against the oracle quotient."""
        self.run_program(program_quotients)

    def test_composite_rational_function(self) -> None:
        """Check a rational function of every variable at every order."""
        self.run_program(program_composite)

    def test_powers_by_a_float_that_is_an_integer_or_a_fraction_without_denominator(
        self,
    ) -> None:
        """Check that ``s ** 2.0`` and ``s ** Fraction(3, 1)`` are integer powers."""
        x, y = exact_variables((F(1, 3), F(-2, 5)), 4)
        s = 2 + x * y - y
        self.assertTrue((s**2.0).same_terms(s * s))
        self.assertTrue((s ** F(3, 1)).same_terms(s * s * s))
        self.assertTrue((s**-2.0).same_terms(1 / (s * s)))
        with self.assertRaises(TypeError):
            s**0.5
        with self.assertRaises(TypeError):
            s ** F(1, 2)

    def test_multiplication_commutes_and_associates_exactly(self) -> None:
        """Check ``a b == b a``, ``(a b) c == a (b c)`` and distributivity exactly."""
        x, y, z = exact_variables((F(1, 2), F(-1, 3), F(2, 5)), 5)
        a = x * y - z + 2
        b = 3 * x * x + y * z - F(1, 4)
        c = (x + y) * (y - z) + 1
        self.assertTrue((a * b).same_terms(b * a))
        self.assertTrue(((a * b) * c).same_terms(a * (b * c)))
        self.assertTrue((a * (b + c)).same_terms(a * b + a * c))
        self.assertTrue(((a * b) / b).same_terms(a))

    def test_cancellation_leaves_no_stored_terms(self) -> None:
        """Check that cancelling terms are removed, not stored as zeros."""
        for order in (0, 1, 3, 5):
            with self.subTest(order=order):
                x, y = exact_variables((F(1, 3), F(-2, 5)), order)
                zero = x * y - y * x
                self.assertEqual(zero.coefficients(), {})
                self.assertEqual(zero.stored_terms, 0)
                self.assertEqual(zero.value, 0)
                self.assertEqual(
                    ((x + y) ** 2 - x * x - 2 * x * y - y * y).stored_terms, 0
                )
                self.assertEqual((x - x).stored_terms, 0)
                self.assertEqual((0 * x).stored_terms, 0)
                one = x / x
                self.assertEqual(one.coefficients(), {(0, 0): 1})
                self.assertEqual((y * y**-1).coefficients(), {(0, 0): 1})
                self.assertEqual((x + 3 - x).coefficients(), {(0, 0): 3})
                ox, oy = oracle_variables((F(1, 3), F(-2, 5)), order)
                self.assert_matches_oracle(x * y - F(1, 3) * y, ox * oy - F(1, 3) * oy)

    def test_products_are_truncated_at_exactly_the_order(self) -> None:
        """Check that terms of degree ``order`` stay and those above are absent."""
        for p in range(0, 7):
            with self.subTest(order=p):
                (x,) = exact_variables((F(0),), p)
                self.assertEqual((x**p).coefficients(), {(p,): 1})
                self.assertEqual((x**p * x).stored_terms, 0)
                self.assertEqual((x ** (p + 1)).stored_terms, 0)
                self.assertEqual(
                    (x ** max(p - 1, 0) * x).coefficients(), {(p,): 1} if p else {}
                )
                a, b = exact_variables((F(0), F(0)), p)
                expected = {(i, p - i): F(math.comb(p, i)) for i in range(p + 1)}
                self.assertEqual(((a + b) ** p).coefficients(), expected)
                self.assertEqual(((a + b) ** (p + 1)).stored_terms, 0)
                shifted = exact_variables((F(1), F(-1)), p)
                lifted = (shifted[0] * shifted[1]) ** 2
                for key in lifted.coefficients():
                    self.assertLessEqual(sum(key), p)

    def test_binomial_and_geometric_closed_forms(self) -> None:
        """Check ``(1 + x + y + z)^n`` and ``1/(1 - a x - b y)`` in closed form."""
        for p in range(0, 6):
            for n in (0, 1, 2, 5, 7):
                with self.subTest(order=p, power=n):
                    x, y, z = exact_variables((F(0),) * 3, p)
                    got = (1 + x + y + z) ** n
                    self.assertEqual(got.coefficients(), so.binomial_power(n, 3, p))
            with self.subTest(order=p, form="geometric"):
                a, b = F(2, 3), F(-3, 7)
                x, y = exact_variables((F(0), F(0)), p)
                got = 1 / (1 - a * x - b * y)
                self.assertEqual(got.coefficients(), so.geometric_2d(a, b, p))
        x, y = series_variables((0.0, 0.0), 5)
        got = 1 / (1 - 0.3 * x - 0.45 * y)
        for alpha, value in so.geometric_2d(F(3, 10), F(9, 20), 5).items():
            self.assertTrue(close(got.taylor_coefficient(alpha), float(value), 1e-12))

    def test_unequal_orders_combine_to_the_lower_order(self) -> None:
        """Check that operands of different orders give a result of the lower order."""
        centre = (F(1, 3), F(-2, 5))
        high = exact_variables(centre, 5)
        low = exact_variables(centre, 3)
        for name, op in [
            ("add", operator.add),
            ("sub", operator.sub),
            ("mul", operator.mul),
            ("div", lambda u, v: u / (v + 4)),
        ]:
            for first, second in [(high, low), (low, high)]:
                with self.subTest(op=name, orders=(first[0].order, second[0].order)):
                    got = op(
                        first[0] * first[1] + first[0],
                        second[1] * second[1] - second[0],
                    )
                    o = oracle_variables(centre, 3)
                    want = op(o[0] * o[1] + o[0], o[1] * o[1] - o[0])
                    self.assert_matches_oracle(got, want)
        with self.assertRaises(ValueError):
            exact_variables((F(1),), 3)[0] + exact_variables((F(1), F(2)), 3)[0]

    def test_box_truncation_is_the_filtered_oracle(self) -> None:
        """Check that a box keeps the oracle result filtered to the box."""
        for caps in [(1, 2), (2, 1), (0, 3), (1, 1)]:
            for order in (3, 4):
                centre = (F(1, 3), F(-2, 5))
                v = exact_variables(centre, order, max_degrees=caps)
                clipped = tuple(min(c, order) for c in caps)
                o = oracle_variables(centre, order)
                for program in (program_product, program_quotients, program_powers):
                    with self.subTest(caps=caps, order=order, program=program.__name__):
                        for s, w in zip(
                            as_tuple(program(v)), as_tuple(program(o)), strict=True
                        ):
                            wanted = {
                                k: c for k, c in w.poly.items() if in_box(k, clipped)
                            }
                            self.assertEqual(s.coefficients(), wanted)
        a, b = exact_variables((F(0), F(0)), 4, max_degrees=(1, 1))
        self.assertEqual((a * a).stored_terms, 0)
        self.assertEqual((a * b).coefficients(), {(1, 1): 1})
        self.assertEqual(((a + b) ** 2).coefficients(), {(1, 1): 2})
        with self.assertRaises(ValueError):
            a.taylor_coefficient((2, 0))


# ---------------------------------------------------------------------------
# 4. Mixed derivatives
# ---------------------------------------------------------------------------


class TestMixedDerivatives(SeriesCase):
    """Genuinely mixed terms are present, exact and consistent."""

    A, B, C = F(1, 2), F(-1, 3), F(2, 7)

    @staticmethod
    def program(v: Sequence[Any]) -> Any:
        """Return ``x^2 y^3 z + x y``."""
        x, y, z = v
        return x**2 * y**3 * z + x * y

    def setUp(self) -> None:
        """Expand the program exactly at order 6 and with the oracle."""
        centre = (self.A, self.B, self.C)
        self.series = self.program(exact_variables(centre, 6))
        self.oracle = self.program(oracle_variables(centre, 6))

    def test_series_equals_the_oracle_and_contains_mixed_terms(self) -> None:
        """Check the whole polynomial and the presence of the top mixed monomial."""
        self.assert_matches_oracle(self.series, self.oracle)
        a, b, c = self.A, self.B, self.C
        self.assertEqual(self.series.taylor_coefficient((2, 3, 1)), 1)
        self.assertEqual(self.series.taylor_coefficient((1, 1, 1)), 6 * a * b**2)
        self.assertEqual(
            self.series.taylor_coefficient((1, 1, 0)), 6 * a * b**2 * c + 1
        )
        self.assertEqual(self.series.taylor_coefficient((0, 2, 1)), 3 * a**2 * b)

    def test_gradient_equals_hand_derivatives(self) -> None:
        """Check the gradient against hand-differentiated expressions."""
        a, b, c = self.A, self.B, self.C
        expected = (2 * a * b**3 * c + b, 3 * a**2 * b**2 * c + a, a**2 * b**3)
        self.assertEqual(self.series.gradient(), expected)

    def test_hessian_equals_hand_derivatives_and_is_symmetric(self) -> None:
        """Check the Hessian against hand derivatives and its symmetry."""
        a, b, c = self.A, self.B, self.C
        expected = (
            (2 * b**3 * c, 6 * a * b**2 * c + 1, 2 * a * b**3),
            (6 * a * b**2 * c + 1, 6 * a**2 * b * c, 3 * a**2 * b**2),
            (2 * a * b**3, 3 * a**2 * b**2, F(0)),
        )
        hess = self.series.hessian()
        self.assertEqual(hess, expected)
        for i in range(3):
            for j in range(3):
                self.assertEqual(hess[i][j], hess[j][i])
                alpha = [0, 0, 0]
                alpha[i] += 1
                alpha[j] += 1
                self.assertEqual(hess[i][j], so.raw_partial(self.oracle.poly, alpha))

    def test_derivative_tensor_matches_the_oracle_and_hand_values(self) -> None:
        """Check every tensor order against raw partials, and hand-derived entries."""
        a, b, c = self.A, self.B, self.C
        for k in range(0, 7):
            with self.subTest(order=k):
                expected = {}
                for alpha in so.graded_exponents(3, k):
                    if sum(alpha) != k:
                        continue
                    value = so.raw_partial(self.oracle.poly, alpha)
                    if value != 0:
                        key = tuple(i for i, n in enumerate(alpha) for _ in range(n))
                        expected[key] = value
                self.assertEqual(self.series.derivative_tensor(k), expected)
        self.assertEqual(self.series.derivative_tensor(0), {(): self.series.value})
        self.assertEqual(self.series.derivative_tensor(3)[(0, 1, 2)], 6 * a * b**2)
        self.assertEqual(self.series.derivative_tensor(3)[(0, 1, 1)], 12 * a * b * c)
        self.assertEqual(self.series.derivative_tensor(3)[(0, 0, 1)], 6 * b**2 * c)
        self.assertEqual(self.series.derivative_tensor(5)[(0, 0, 1, 1, 2)], 12 * b)
        self.assertEqual(self.series.derivative_tensor(6), {(0, 0, 1, 1, 1, 2): 12})
        with self.assertRaises(ValueError):
            self.series.derivative_tensor(7)
        with self.assertRaises(ValueError):
            self.series.derivative_tensor(-1)

    def test_directional_derivatives(self) -> None:
        """Check ``d^k/dt^k f(x0 + t v)`` against the oracle composition with a line."""
        for direction in [
            (F(1), F(0), F(0)),
            (F(2), F(-1), F(3)),
            (F(-1, 2), F(3, 5), F(1, 7)),
        ]:
            line = [{(1,): v} for v in direction]
            along = so.poly_compose(self.oracle.poly, line, 6, dimension=1)
            for k in range(0, 7):
                with self.subTest(direction=direction, order=k):
                    expected = along.get((k,), 0) * math.factorial(k)
                    self.assertEqual(
                        self.series.directional_derivative(direction, k), expected
                    )
        self.assertEqual(
            self.series.directional_derivative((F(1), F(2), F(3))),
            sum(g * v for g, v in zip(self.series.gradient(), (1, 2, 3), strict=True)),
        )
        with self.assertRaises(ValueError):
            self.series.directional_derivative((1, 2), 1)
        with self.assertRaises(ValueError):
            self.series.directional_derivative((1, 2, 3), 7)

    def test_mixed_derivatives_of_a_float_series_match_forward_autodiff(self) -> None:
        """Check gradient and Hessian of a float series against forward AD."""

        def f(v: Sequence[Any]) -> Any:
            """Return a smooth function with mixed terms."""
            x, y, z = v
            return admath.exp(x * y) * admath.sin(z + x) + y * y * z / (1 + x * x)

        point = (0.31, -0.42, 0.77)
        series = taylor_expand(f, point, 3)[0]
        for got, want in zip(series.gradient(), gradient(f, point), strict=True):
            self.assertTrue(close(got, want, 1e-12))
        for row_s, row_a in zip(series.hessian(), hessian(f, point), strict=True):
            for got, want in zip(row_s, row_a, strict=True):
                self.assertTrue(close(got, want, 1e-12))


# ---------------------------------------------------------------------------
# 5. Elementary functions against mpmath
# ---------------------------------------------------------------------------

mp = mpmath

ELEMENTARY_2D: list[tuple[str, Callable[..., Any], Callable[..., Any]]] = [
    ("exp", lambda x, y: admath.exp(x * y - x), lambda x, y: mp.exp(x * y - x)),
    ("expm1", lambda x, y: admath.expm1(x * y), lambda x, y: mp.expm1(x * y)),
    ("log", lambda x, y: admath.log(2 + x + y * y), lambda x, y: mp.log(2 + x + y * y)),
    (
        "log1p",
        lambda x, y: admath.log1p(x * x + y * y),
        lambda x, y: mp.log1p(x * x + y * y),
    ),
    ("log2", lambda x, y: admath.log2(2 + x * y), lambda x, y: mp.log(2 + x * y, 2)),
    ("log10", lambda x, y: admath.log10(3 + y - x), lambda x, y: mp.log10(3 + y - x)),
    ("sqrt", lambda x, y: admath.sqrt(3 + x - y), lambda x, y: mp.sqrt(3 + x - y)),
    (
        "real power",
        lambda x, y: (2 + x * y) ** 1.7,
        lambda x, y: (2 + x * y) ** mp.mpf(1.7),
    ),
    (
        "negative real power",
        lambda x, y: (2 + y) ** -0.6,
        lambda x, y: (2 + y) ** mp.mpf(-0.6),
    ),
    ("series power", lambda x, y: (2 + x) ** y, lambda x, y: (2 + x) ** y),
    (
        "number power",
        lambda x, y: 1.5 ** (x * y - y),
        lambda x, y: mp.mpf(1.5) ** (x * y - y),
    ),
    ("sin", lambda x, y: admath.sin(x + 2 * y), lambda x, y: mp.sin(x + 2 * y)),
    ("cos", lambda x, y: admath.cos(x * y), lambda x, y: mp.cos(x * y)),
    ("tan", lambda x, y: admath.tan(x - y / 3), lambda x, y: mp.tan(x - y / 3)),
    ("sinh", lambda x, y: admath.sinh(x + y), lambda x, y: mp.sinh(x + y)),
    ("cosh", lambda x, y: admath.cosh(x * y), lambda x, y: mp.cosh(x * y)),
    ("tanh", lambda x, y: admath.tanh(x - 2 * y), lambda x, y: mp.tanh(x - 2 * y)),
    (
        "asin",
        lambda x, y: admath.asin(0.3 * x + 0.2 * y + 0.1),
        lambda x, y: mp.asin(0.3 * x + 0.2 * y + 0.1),
    ),
    (
        "acos",
        lambda x, y: admath.acos(0.4 * x - 0.3 * y),
        lambda x, y: mp.acos(0.4 * x - 0.3 * y),
    ),
    ("atan", lambda x, y: admath.atan(3 * x - y), lambda x, y: mp.atan(3 * x - y)),
    ("atan2", lambda x, y: admath.atan2(y, x), lambda x, y: mp.atan2(y, x)),
    (
        "atan2 constant",
        lambda x, y: admath.atan2(1.5, x * y),
        lambda x, y: mp.atan2(mp.mpf(1.5), x * y),
    ),
    ("erf", lambda x, y: admath.erf(x + y), lambda x, y: mp.erf(x + y)),
    ("erfc", lambda x, y: admath.erfc(x * y), lambda x, y: mp.erfc(x * y)),
    (
        "hypot",
        lambda x, y: admath.hypot(x, y, 2.0),
        lambda x, y: mp.sqrt(x * x + y * y + 4),
    ),
    (
        "fsum",
        lambda x, y: admath.fsum([x, y * y, 1.0, x * y]),
        lambda x, y: x + y * y + 1 + x * y,
    ),
    ("abs", lambda x, y: abs(y) * x, lambda x, y: abs(y) * x),
    (
        "quotient",
        lambda x, y: (1 + x * y) / (2 + x - y * y),
        lambda x, y: (1 + x * y) / (2 + x - y * y),
    ),
    ("integer power", lambda x, y: (2 + x * y) ** -3, lambda x, y: (2 + x * y) ** -3),
    (
        "composite",
        lambda x, y: admath.sin(x) / (1 + y * admath.cos(x)) ** 2,
        lambda x, y: mp.sin(x) / (1 + y * mp.cos(x)) ** 2,
    ),
]

ELEMENTARY_1D: list[tuple[str, Callable[..., Any], Callable[..., Any]]] = [
    ("exp", lambda x: admath.exp(2 * x), lambda x: mp.exp(2 * x)),
    ("expm1", lambda x: admath.expm1(x), lambda x: mp.expm1(x)),
    ("log", lambda x: admath.log(3 + x), lambda x: mp.log(3 + x)),
    ("log1p", lambda x: admath.log1p(x * x), lambda x: mp.log1p(x * x)),
    ("sqrt", lambda x: admath.sqrt(2 + x * x), lambda x: mp.sqrt(2 + x * x)),
    ("power", lambda x: (2 + x) ** 1.7, lambda x: (2 + x) ** mp.mpf(1.7)),
    ("tan", lambda x: admath.tan(x / 2), lambda x: mp.tan(x / 2)),
    ("tanh", lambda x: admath.tanh(x), lambda x: mp.tanh(x)),
    ("asin", lambda x: admath.asin(x / 3), lambda x: mp.asin(x / 3)),
    ("acos", lambda x: admath.acos(x / 3), lambda x: mp.acos(x / 3)),
    ("atan", lambda x: admath.atan(2 * x), lambda x: mp.atan(2 * x)),
    ("erf", lambda x: admath.erf(x), lambda x: mp.erf(x)),
    ("erfc", lambda x: admath.erfc(x), lambda x: mp.erfc(x)),
    (
        "sinh cosh",
        lambda x: admath.sinh(x) * admath.cosh(x),
        lambda x: mp.sinh(x) * mp.cosh(x),
    ),
    (
        "sin cos",
        lambda x: admath.sin(x) + admath.cos(2 * x),
        lambda x: mp.sin(x) + mp.cos(2 * x),
    ),
    ("series power", lambda x: (2 + x) ** x, lambda x: (2 + x) ** x),
]


class TestElementaryFunctions(unittest.TestCase):
    """Float series of elementary functions against 40-digit derivatives."""

    def check_table(
        self,
        table: list[tuple[str, Callable[..., Any], Callable[..., Any]]],
        centres: Sequence[Sequence[float]],
        order: int,
    ) -> None:
        """Compare every Taylor coefficient of every function at every centre."""
        for name, on_series, on_mp in table:
            for centre in centres:
                with self.subTest(function=name, centre=centre, order=order):
                    series = on_series(*series_variables(centre, order))
                    reference = mp_taylor_table(on_mp, centre, order)
                    for alpha, value in reference.items():
                        got = series.taylor_coefficient(alpha)
                        self.assertTrue(
                            close(got, value),
                            f"alpha={alpha}: got {got!r}, reference {value!r}",
                        )

    def test_functions_of_two_variables_at_three_centres(self) -> None:
        """Check all mixed coefficients up to order 4 at three centres."""
        centres = [(0.3, -0.7), (-0.45, 0.8), (1.2, 0.35)]
        self.check_table(ELEMENTARY_2D, centres, 4)

    def test_functions_of_two_variables_at_a_higher_order(self) -> None:
        """Check all mixed coefficients up to order 5 at one centre."""
        self.check_table(ELEMENTARY_2D, [(0.25, -0.55)], 5)

    def test_functions_of_one_variable_to_order_six(self) -> None:
        """Check one-variable coefficients up to order 6 at three centres."""
        self.check_table(ELEMENTARY_1D, [(0.4,), (-0.9,), (1.1,)], 6)

    def test_closed_form_of_the_exponential_of_a_linear_form(self) -> None:
        """Check ``exp(w.x)`` against the exact rational part times a float factor."""
        weights = (F(3, 4), F(-2, 3), F(1, 5))
        centre = (0.2, -0.3, 0.45)
        order = 5
        rational = so.exp_linear_rational_part(weights, order)
        with mpmath.workdps(40):
            scale = float(
                mpmath.exp(
                    sum(
                        mpmath.mpf(float(w)) * mpmath.mpf(c)
                        for w, c in zip(weights, centre, strict=True)
                    )
                )
            )
        x = series_variables(centre, order)
        ws = [float(w) for w in weights]
        argument = ws[0] * x[0] + ws[1] * x[1] + ws[2] * x[2]
        series = admath.exp(argument)
        for alpha in so.graded_exponents(3, order):
            expected = scale * float(rational.get(alpha, 0))
            self.assertTrue(
                close(series.taylor_coefficient(alpha), expected, 1e-9), alpha
            )

    def test_power_and_function_identities(self) -> None:
        """Check ``exp(log s) == s``, ``sqrt(s)**2 == s`` and ``sin^2 + cos^2 == 1``."""
        x, y = series_variables((0.3, -0.2), 5)
        s = 2 + x * y + y
        pairs = [
            ("exp-log", admath.exp(admath.log(s)), s),
            ("sqrt-square", admath.sqrt(s) * admath.sqrt(s), s),
            ("power", (s**1.5) ** (1 / 1.5), s),
        ]
        for label, got, want in pairs:
            for alpha in so.graded_exponents(2, 5):
                with self.subTest(identity=label, alpha=alpha):
                    self.assertTrue(
                        close(
                            got.taylor_coefficient(alpha),
                            want.taylor_coefficient(alpha),
                            1e-12,
                        )
                    )
        unit = admath.sin(s) ** 2 + admath.cos(s) ** 2
        for alpha in so.graded_exponents(2, 5):
            with self.subTest(identity="sin2+cos2", alpha=alpha):
                self.assertTrue(
                    close(unit.taylor_coefficient(alpha), float(alpha == (0, 0)), 1e-12)
                )


# ---------------------------------------------------------------------------
# 6. Domains, kinks and refused conversions
# ---------------------------------------------------------------------------


class TestDomainsAndKinks(unittest.TestCase):
    """Documented exceptions at kinks, outside domains and for lossy conversions."""

    def assert_plain_value_error(self, call: Callable[[], Any]) -> None:
        """Check a ``ValueError`` that is not the kink error."""
        with self.assertRaises(ValueError) as caught:
            call()
        self.assertNotIsInstance(caught.exception, NonDifferentiableError)

    def test_kinks_raise_non_differentiable_above_order_zero(self) -> None:
        """Check ``abs``, ``sqrt``, powers, ``asin``, ``acos``, ``hypot`` at kinks."""
        for order in (1, 2, 4):
            with self.subTest(order=order):
                (x,) = series_variables((0.0,), order)
                (one,) = series_variables((1.0,), order)
                (minus,) = series_variables((-1.0,), order)
                (u, w) = series_variables((0.0, 0.0), order)
                for name, call in [
                    ("abs", lambda x=x: abs(x)),
                    ("sqrt", lambda x=x: admath.sqrt(x)),
                    ("power 0.5", lambda x=x: x**0.5),
                    ("power 1.7", lambda x=x: x**1.7),
                    ("asin 1", lambda one=one: admath.asin(one)),
                    ("asin -1", lambda minus=minus: admath.asin(minus)),
                    ("acos 1", lambda one=one: admath.acos(one)),
                    ("acos -1", lambda minus=minus: admath.acos(minus)),
                    ("hypot", lambda u=u, w=w: admath.hypot(u, w)),
                ]:
                    with self.subTest(function=name):
                        with self.assertRaises(NonDifferentiableError):
                            call()

    def test_kinks_are_harmless_at_order_zero(self) -> None:
        """Check that order 0 returns the value at a kink."""
        (x,) = series_variables((0.0,), 0)
        (one,) = series_variables((1.0,), 0)
        (u, w) = series_variables((0.0, 0.0), 0)
        self.assertEqual(abs(x).value, 0.0)
        self.assertEqual(admath.sqrt(x).value, 0.0)
        self.assertEqual((x**0.5).value, 0.0)
        self.assertAlmostEqual(admath.asin(one).value, math.pi / 2, places=15)
        self.assertEqual(admath.acos(one).value, 0.0)
        self.assertEqual(admath.hypot(u, w).value, 0.0)

    def test_abs_away_from_zero_follows_the_sign(self) -> None:
        """Check ``abs`` for positive and negative constant terms."""
        x, y = series_variables((0.5, -0.5), 3)
        self.assertTrue(abs(x).same_terms(x))
        self.assertTrue(abs(y).same_terms(-y))
        self.assertTrue(abs(x * y - 1).same_terms(1 - x * y))

    def test_values_outside_the_domain_raise_value_error(self) -> None:
        """Check ``sqrt``, ``log``, ``asin`` and real powers outside their domains."""
        for value in (-1.0, -0.5):
            with self.subTest(constant=value):
                (x,) = series_variables((value,), 3)
                self.assert_plain_value_error(lambda x=x: admath.sqrt(x))
                self.assert_plain_value_error(lambda x=x: admath.log(x))
                self.assert_plain_value_error(lambda x=x: x**0.5)
        (zero,) = series_variables((0.0,), 3)
        self.assert_plain_value_error(lambda: admath.log(zero))
        self.assert_plain_value_error(lambda: admath.log2(zero))
        self.assert_plain_value_error(lambda: admath.log10(zero))
        (m,) = series_variables((-1.0,), 3)
        self.assert_plain_value_error(lambda: admath.log1p(m))
        (big,) = series_variables((1.5,), 3)
        self.assert_plain_value_error(lambda: admath.asin(big))
        self.assert_plain_value_error(lambda: admath.acos(big))
        (neg,) = series_variables((-2.0,), 3)
        self.assert_plain_value_error(lambda: (-2.0) ** neg)

    def test_number_to_a_series_power_with_a_zero_base(self) -> None:
        """Check ``0 ** s`` for a positive and a nonpositive constant exponent."""
        (positive,) = series_variables((1.5,), 3)
        self.assertEqual((0.0**positive).stored_terms, 0)
        for value in (0.0, -1.0):
            (nonpositive,) = series_variables((value,), 3)
            self.assert_plain_value_error(lambda n=nonpositive: 0.0**n)

    def test_division_by_a_series_without_constant_term(self) -> None:
        """Check ``ZeroDivisionError`` for division by a vanishing constant term."""
        for exact in (False, True):
            with self.subTest(exact=exact):
                zero = F(0) if exact else 0.0
                x, y = series_variables((zero, F(1) if exact else 1.0), 3, exact=exact)
                with self.assertRaises(ZeroDivisionError):
                    y / x
                with self.assertRaises(ZeroDivisionError):
                    1 / x
                with self.assertRaises(ZeroDivisionError):
                    x**-1
                with self.assertRaises(ZeroDivisionError):
                    x**-3
                with self.assertRaises(ZeroDivisionError):
                    x / 0
                with self.assertRaises(ZeroDivisionError):
                    x / 0.0
                with self.assertRaises(ZeroDivisionError):
                    (y - 1 + x) / (x * x)
                self.assertEqual((x**0).coefficients(), {(0, 0): 1})

    def test_atan2_at_the_origin_is_refused(self) -> None:
        """Check that ``atan2`` at the origin raises a zero division."""
        x, y = series_variables((0.0, 0.0), 2)
        with self.assertRaises(ZeroDivisionError):
            admath.atan2(y, x)

    def test_conversions_that_would_drop_the_derivatives_are_refused(self) -> None:
        """Check ``float``, ``int``, ``round``, ``math.floor``, ``//`` and ``%``."""
        (x,) = series_variables((0.7,), 2)
        for name, call in [
            ("float", lambda: float(x)),
            ("int", lambda: int(x)),
            ("complex", lambda: complex(x)),
            ("round", lambda: round(x)),
            ("round digits", lambda: round(x, 2)),
            ("floor", lambda: math.floor(x)),
            ("ceil", lambda: math.ceil(x)),
            ("trunc", lambda: math.trunc(x)),
            ("index", lambda: operator.index(x)),
            ("math.exp", lambda: math.exp(x)),
            ("floordiv", lambda: x // 2),
            ("rfloordiv", lambda: 2 // x),
            ("mod", lambda: x % 2),
            ("rmod", lambda: 2 % x),
        ]:
            with self.subTest(operation=name):
                with self.assertRaises(AutodiffUnsupportedError):
                    call()
        (e,) = series_variables((F(7, 10),), 2, exact=True)
        with self.assertRaises(AutodiffUnsupportedError):
            float(e)

    def test_functions_without_a_series_rule_are_refused(self) -> None:
        """Check that ``lgamma``, ``digamma`` and ``trigamma`` are unsupported."""
        (x,) = series_variables((1.5,), 2)
        for function in (admath.lgamma, admath.digamma, admath.trigamma):
            with self.subTest(function=function.__name__):
                with self.assertRaises(AutodiffUnsupportedError):
                    function(x)

    def test_exact_series_refuse_transcendental_functions(self) -> None:
        """Check the ``TypeError`` of every function that leaves the rationals."""
        x, y = series_variables((F(1, 3), F(1, 2)), 3, exact=True)
        for name, call in [
            ("exp", lambda: admath.exp(x)),
            ("expm1", lambda: admath.expm1(x)),
            ("log", lambda: admath.log(y)),
            ("log1p", lambda: admath.log1p(x)),
            ("log2", lambda: admath.log2(y)),
            ("log10", lambda: admath.log10(y)),
            ("sqrt", lambda: admath.sqrt(y)),
            ("sin", lambda: admath.sin(x)),
            ("cos", lambda: admath.cos(x)),
            ("tan", lambda: admath.tan(x)),
            ("sinh", lambda: admath.sinh(x)),
            ("cosh", lambda: admath.cosh(x)),
            ("tanh", lambda: admath.tanh(x)),
            ("asin", lambda: admath.asin(x)),
            ("acos", lambda: admath.acos(x)),
            ("atan", lambda: admath.atan(x)),
            ("erf", lambda: admath.erf(x)),
            ("erfc", lambda: admath.erfc(x)),
            ("atan2", lambda: admath.atan2(y, x)),
            ("hypot", lambda: admath.hypot(x, y)),
            ("real power", lambda: x**0.5),
            ("fraction power", lambda: x ** F(1, 3)),
            ("series power", lambda: x**y),
            ("number power", lambda: 2**x),
        ]:
            with self.subTest(function=name):
                with self.assertRaises(TypeError):
                    call()

    def test_exact_series_of_functions_with_rational_coefficients(self) -> None:
        """Check special points where elementary functions have rational terms."""
        order = 9
        points: dict[str, F] = {
            name: F(0)
            for name in (
                "exp",
                "expm1",
                "log1p",
                "sin",
                "cos",
                "tan",
                "sinh",
                "cosh",
                "tanh",
                "asin",
                "atan",
            )
        }
        points |= {"log": F(1), "sqrt": F(9, 4)}
        for name, start in points.items():
            with self.subTest(function=name):
                function = getattr(admath, name)
                (x,) = series_variables((start,), order, exact=True)
                got = function(x)
                self.assertTrue(got.exact)
                (y,) = series_variables((float(start),), order)
                want = function(y)
                exact, rounded = got.coefficients(), want.coefficients()
                for k in range(order + 1):
                    term = exact.get((k,), F(0))
                    self.assertIsInstance(term, F)
                    self.assertAlmostEqual(
                        float(term), float(rounded.get((k,), 0.0)), delta=1e-12
                    )
        x, y = series_variables((F(0), F(0)), 6, exact=True)
        whole = admath.sin(x + y)
        parts = admath.sin(x) * admath.cos(y) + admath.cos(x) * admath.sin(y)
        self.assertTrue(whole.same_terms(parts))
        with self.assertRaises(TypeError):
            admath.sqrt(series_variables((F(2),), 2, exact=True)[0])
        with self.assertRaises(TypeError):
            admath.sqrt(series_variables((F(0),), 2, exact=True)[0])
        with self.assertRaises(TypeError):
            admath.cos(1 + x)

    def test_exact_fsum_is_an_exact_sum(self) -> None:
        """Check that ``fsum`` of exact series and numbers is exact."""
        x, y = series_variables((F(1, 3), F(1, 2)), 3, exact=True)
        got = admath.fsum([x, y * y, F(1, 7), x * y])
        want = x + y * y + F(1, 7) + x * y
        self.assertTrue(got.same_terms(want))
        self.assertTrue(got.exact)
        fx = series_variables((0.5, 0.5), 3)[0]
        with self.assertRaises(TypeError):
            admath.fsum([x, fx])

    def test_non_finite_values_are_refused(self) -> None:
        """Check that non-finite centres, scalars and overflowing results raise."""
        with self.assertRaises(ValueError):
            series_variables((float("inf"), 1.0), 2)
        with self.assertRaises(ValueError):
            series_variables((float("nan"),), 2)
        with self.assertRaises(ValueError):
            series_variables((), 2)
        with self.assertRaises(TypeError):
            series_variables("12", 2)
        with self.assertRaises(TypeError):
            series_variables((1, "a"), 2)
        (x,) = series_variables((1.0,), 3)
        with self.assertRaises(ValueError):
            x + float("inf")
        with self.assertRaises(OverflowError):
            x * 1e308 * 1e10


# ---------------------------------------------------------------------------
# 7. Exact and float series
# ---------------------------------------------------------------------------


class TestExactFloatSeparation(SeriesCase):
    """Exact and float series are never mixed silently."""

    def test_series_of_different_kinds_do_not_combine(self) -> None:
        """Check the ``TypeError`` of every binary operation across kinds."""
        e = series_variables((F(1, 3), F(1, 2)), 3, exact=True)
        f = series_variables((0.5, 0.25), 3)
        for name, op in [
            ("add", operator.add),
            ("sub", operator.sub),
            ("mul", operator.mul),
            ("div", operator.truediv),
        ]:
            with self.subTest(operation=name):
                with self.assertRaises(TypeError):
                    op(e[0], f[1])
                with self.assertRaises(TypeError):
                    op(f[0], e[1])
        with self.assertRaises(TypeError):
            e[0].substitute([f[0], f[1]])

    def test_scalars_take_the_kind_of_the_series(self) -> None:
        """Check that floats enter exact series exactly and fractions enter floats."""
        (e,) = series_variables((F(1, 3),), 2, exact=True)
        got = e + 0.1
        self.assertEqual(got.value, F(1, 3) + Fraction(0.1))
        self.assertIsInstance(got.value, Fraction)
        self.assertEqual((e * 0.1).taylor_coefficient((1,)), Fraction(0.1))
        (f,) = series_variables((0.25,), 2)
        got = f + F(1, 3)
        self.assertIsInstance(got.value, float)
        self.assertEqual(got.value, 0.25 + float(F(1, 3)))
        self.assertFalse(got.exact)
        with self.assertRaises(TypeError):
            e + "1"
        with self.assertRaises(TypeError):
            e + True

    def test_conversions_round_trip(self) -> None:
        """Check ``to_exact`` (lossless), ``to_float`` (rounding) and identities."""
        x, y = series_variables((0.3, -0.7), 4)
        series = x * y / (2 + x) - y**3
        exact = series.to_exact()
        self.assertTrue(exact.exact)
        for alpha, value in series.coefficients().items():
            self.assertEqual(exact.taylor_coefficient(alpha), Fraction(value))
        self.assertTrue(exact.to_float().same_terms(series))
        self.assertIs(exact.to_exact(), exact)
        self.assertIs(series.to_float(), series)
        rational = series_variables((F(1, 3), F(-2, 7)), 4, exact=True)
        got = (rational[0] * rational[1] / 3).to_float()
        self.assertFalse(got.exact)
        for alpha, value in (rational[0] * rational[1] / 3).coefficients().items():
            self.assertEqual(got.taylor_coefficient(alpha), float(value))
        self.assertFalse(series.same_terms(exact))
        tiny = TruncatedSeries(
            monomial_basis(1, 2), {(1,): F(1, 10**400), (0,): 1}, exact=True
        )
        self.assertEqual(tiny.to_float().coefficients(), {(0,): 1.0})
        huge = TruncatedSeries(monomial_basis(1, 2), {(1,): F(10**400)}, exact=True)
        with self.assertRaises(OverflowError):
            huge.to_float()

    def test_exact_arithmetic_has_no_rounding(self) -> None:
        """Check a float expression against the exact result of its stored rationals."""
        centre = (0.1, 0.7)
        xf = series_variables(centre, 4)
        xe = series_variables((Fraction(0.1), Fraction(0.7)), 4, exact=True)
        exact = (xe[0] * xe[1] + 3) / (xe[0] - 2)
        approx = (xf[0] * xf[1] + 3) / (xf[0] - 2)
        for alpha, value in exact.coefficients().items():
            self.assertTrue(
                close(approx.taylor_coefficient(alpha), float(value), 1e-13)
            )
        self.assertTrue(exact.to_float().exact is False)
        self.assertEqual(
            exact.value, (Fraction(0.1) * Fraction(0.7) + 3) / (Fraction(0.1) - 2)
        )

    def test_comparisons_read_the_constant_term_and_same_terms_reads_all(self) -> None:
        """Check ``==`` on constant terms versus ``same_terms`` on all coefficients."""
        x, y = series_variables((F(1, 2), F(1, 2)), 2, exact=True)
        self.assertEqual(x, y)
        self.assertFalse(x.same_terms(y))
        self.assertTrue(x.same_terms(x + 0))
        self.assertLess(x, 1)
        self.assertGreater(x + 1, y)
        self.assertTrue(x != 3)
        self.assertFalse(x.same_terms(3))
        self.assertTrue(bool(x))
        self.assertFalse(bool(x - x))


# ---------------------------------------------------------------------------
# 8. Calculus
# ---------------------------------------------------------------------------


class TestCalculus(SeriesCase):
    """Differentiation and integration of series in exact arithmetic."""

    CENTRE = (F(1, 3), F(-2, 5), F(3, 4))

    def pair(self, order: int) -> tuple[TruncatedSeries, OraclePoly]:
        """Return a series of three variables and its oracle polynomial."""
        return (
            program_composite(exact_variables(self.CENTRE, order)),
            program_composite(oracle_variables(self.CENTRE, order)),
        )

    def test_differentiate_equals_the_oracle_derivative_and_lowers_the_order(
        self,
    ) -> None:
        """Check ``differentiate(i)`` against ``poly_derivative`` at order ``p - 1``."""
        for order in range(1, 6):
            series, oracle = self.pair(order)
            for i in range(3):
                with self.subTest(order=order, variable=i):
                    got = series.differentiate(i)
                    want = OraclePoly(3, order - 1, so.poly_derivative(oracle.poly, i))
                    self.assertEqual(got.order, order - 1)
                    self.assert_matches_oracle(got, want)

    def test_integrate_equals_the_oracle_integral_and_keeps_the_order(self) -> None:
        """Check ``integrate(i)`` against ``poly_integral`` in the same basis."""
        for order in range(0, 6):
            series, oracle = self.pair(order)
            for i in range(3):
                with self.subTest(order=order, variable=i):
                    got = series.integrate(i)
                    want = OraclePoly(3, order, so.poly_integral(oracle.poly, i, order))
                    self.assertEqual(got.order, order)
                    self.assert_matches_oracle(got, want)

    def test_derivative_of_integral_is_the_identity_up_to_the_order(self) -> None:
        """Check ``d/dx_i (integral_i s) == s`` truncated one order lower."""
        for order in range(1, 6):
            series, _ = self.pair(order)
            for i in range(3):
                with self.subTest(order=order, variable=i):
                    back = series.integrate(i).differentiate(i)
                    self.assertTrue(back.same_terms(series.truncate(order - 1)))

    def test_integral_of_derivative_drops_the_slice_at_zero(self) -> None:
        """Check ``integral_i d/dx_i s == s - s|_(dx_i = 0)`` one order lower."""
        for order in range(1, 6):
            series, _ = self.pair(order)
            for i in range(3):
                with self.subTest(order=order, variable=i):
                    got = series.differentiate(i).integrate(i)
                    kept = {
                        k: v
                        for k, v in series.truncate(order - 1).coefficients().items()
                        if k[i] > 0
                    }
                    self.assertEqual(got.coefficients(), kept)

    def test_mixed_partials_commute_and_match_the_oracle(self) -> None:
        """Check ``d_i d_j == d_j d_i`` and agreement with the oracle for all pairs."""
        series, oracle = self.pair(5)
        for i, j in itertools.product(range(3), repeat=2):
            with self.subTest(pair=(i, j)):
                ij = series.differentiate(i).differentiate(j)
                ji = series.differentiate(j).differentiate(i)
                self.assertTrue(ij.same_terms(ji))
                poly = so.poly_derivative(so.poly_derivative(oracle.poly, i), j)
                self.assert_matches_oracle(ij, OraclePoly(3, 3, poly))
                si = series.integrate(i).integrate(j)
                sj = series.integrate(j).integrate(i)
                self.assertTrue(si.same_terms(sj))

    def test_product_and_quotient_rules(self) -> None:
        """Check Leibniz's rule and the quotient rule exactly."""
        x, y, z = exact_variables(self.CENTRE, 5)
        f = x * y + z * z - 1
        g = 2 + x * y * z + y
        for i in range(3):
            with self.subTest(variable=i):
                lhs = (f * g).differentiate(i)
                rhs = f.differentiate(i) * g + f * g.differentiate(i)
                self.assertTrue(lhs.same_terms(rhs))
                quotient = (f / g).differentiate(i)
                rule = (f.differentiate(i) * g - f * g.differentiate(i)) / (g * g)
                self.assertTrue(quotient.same_terms(rule))

    def test_derivatives_of_a_polynomial_by_hand(self) -> None:
        """Check ``d/dx`` and ``d/dy`` of ``x^3 y^2`` expanded at a nonzero centre."""
        a, b = F(2, 3), F(-3, 5)
        x, y = exact_variables((a, b), 5)
        s = x**3 * y**2
        dx = s.differentiate(0)
        dy = s.differentiate(1)
        for i in range(0, 3):
            for j in range(0, 3):
                if i + j > 4:
                    continue
                self.assertEqual(
                    dx.taylor_coefficient((i, j)),
                    3 * math.comb(2, i) * a ** (2 - i) * math.comb(2, j) * b ** (2 - j),
                )
        self.assertEqual(dy.taylor_coefficient((3, 1)), 2)
        self.assertEqual(dy.taylor_coefficient((2, 0)), 2 * 3 * a * b)

    def test_refusals(self) -> None:
        """Check the errors for order 0, a bad variable and a box with no power."""
        (x,) = exact_variables((F(1),), 0)
        with self.assertRaises(ValueError):
            x.differentiate(0)
        y, z = exact_variables((F(1), F(2)), 3)
        with self.assertRaises(ValueError):
            y.differentiate(2)
        with self.assertRaises(ValueError):
            y.differentiate(-1)
        with self.assertRaises(TypeError):
            y.differentiate(0.0)
        with self.assertRaises(ValueError):
            y.integrate(5)
        u, w = exact_variables((F(1), F(2)), 3, max_degrees=(0, 3))
        with self.assertRaises(ValueError):
            u.differentiate(0)
        self.assertEqual(w.differentiate(1).coefficients(), {(0, 0): 1})
        self.assertEqual(w.differentiate(1).basis, monomial_basis(2, 2, (0, 2)))


# ---------------------------------------------------------------------------
# 9. Evaluation, substitution and truncation
# ---------------------------------------------------------------------------


class TestEvaluationAndSubstitution(SeriesCase):
    """Evaluation at a displacement, substitution of series, and truncation."""

    def test_evaluate_equals_the_oracle_polynomial_exactly(self) -> None:
        """Check ``evaluate`` against ``poly_eval`` with rational displacements."""
        centre = (F(1, 2), F(-1, 3), F(2, 5))
        for order in (0, 1, 2, 4, 5):
            series = program_composite(exact_variables(centre, order))
            oracle = program_composite(oracle_variables(centre, order))
            for displacement in [
                (F(0), F(0), F(0)),
                (F(1, 3), F(-2, 7), F(3, 5)),
                (F(-1, 4), F(5, 6), F(1, 9)),
                (F(2), F(0), F(-3)),
            ]:
                with self.subTest(order=order, displacement=displacement):
                    self.assertEqual(
                        series.evaluate(displacement),
                        so.poly_eval(oracle.poly, displacement),
                    )
            self.assertEqual(series.evaluate((0, 0, 0)), series.value)
            self.assertEqual(
                series.evaluate([0.25, -0.5, 0.125]),
                so.poly_eval(oracle.poly, (F(1, 4), F(-1, 2), F(1, 8))),
            )

    def test_evaluate_of_a_float_series_matches_the_exact_value(self) -> None:
        """Check a float evaluation against the exact one to rounding."""
        centre = (F(1, 2), F(-1, 3), F(2, 5))
        exact = program_composite(exact_variables(centre, 5))
        approx = exact.to_float()
        displacement = (0.12, -0.07, 0.2)
        want = float(exact.evaluate(tuple(Fraction(v) for v in displacement)))
        self.assertTrue(close(approx.evaluate(displacement), want, 1e-12))

    def test_evaluate_refuses_bad_displacements(self) -> None:
        """Check the errors for a wrong length, a non-number and a non-finite entry."""
        x, y = exact_variables((F(1), F(2)), 3)
        with self.assertRaises(ValueError):
            (x * y).evaluate((1,))
        with self.assertRaises(TypeError):
            (x * y).evaluate("12")
        with self.assertRaises(ValueError):
            (x * y).evaluate((1.0, float("inf")))

    def test_substitution_equals_oracle_composition(self) -> None:
        """Check ``substitute`` against ``poly_compose`` with series and numbers."""
        outer_centre = (F(1, 3), F(-2, 5))
        inner_centre = (F(1, 2), F(-1, 3), F(2, 7))
        for outer_order, inner_order in [(5, 4), (3, 4), (4, 4), (2, 5)]:
            outer = program_quotients(exact_variables(outer_centre, outer_order))[0]
            outer_o = program_quotients(oracle_variables(outer_centre, outer_order))[0]
            xs = exact_variables(inner_centre, inner_order)
            xo = oracle_variables(inner_centre, inner_order)
            arguments = [xs[0] * xs[1] - xs[2] + 1, 2 * xs[2] - xs[0] * xs[0]]
            polys = [xo[0] * xo[1] - xo[2] + 1, 2 * xo[2] - xo[0] * xo[0]]
            with self.subTest(orders=(outer_order, inner_order)):
                got = outer.substitute(arguments)
                want = so.poly_compose(
                    outer_o.poly, [p.poly for p in polys], inner_order, dimension=3
                )
                self.assert_matches_oracle(got, OraclePoly(3, inner_order, want))
            with self.subTest(orders=(outer_order, inner_order), mixed="number"):
                got = outer.substitute([arguments[0], F(2, 3)])
                want = so.poly_compose(
                    outer_o.poly,
                    [polys[0].poly, so.poly_const(3, F(2, 3))],
                    inner_order,
                    dimension=3,
                )
                self.assert_matches_oracle(got, OraclePoly(3, inner_order, want))
                swapped = outer.substitute([F(2, 3), arguments[1]])
                want = so.poly_compose(
                    outer_o.poly,
                    [so.poly_const(3, F(2, 3)), polys[1].poly],
                    inner_order,
                    dimension=3,
                )
                self.assert_matches_oracle(swapped, OraclePoly(3, inner_order, want))

    def test_substitution_refusals(self) -> None:
        """Check the errors for a wrong count, no series argument and mixed kinds."""
        x, y = exact_variables((F(1), F(2)), 3)
        s = x * y + x
        with self.assertRaises(ValueError):
            s.substitute([x])
        with self.assertRaises(ValueError):
            s.substitute([F(1), F(2)])
        with self.assertRaises(TypeError):
            s.substitute([x, series_variables((1.0, 2.0), 3)[0]])
        with self.assertRaises(TypeError):
            s.substitute("xy")

    def test_substitution_with_zero_constant_terms_is_the_composition(self) -> None:
        """Check ``substitute`` with arguments that vanish at the origin."""
        a, b = F(1, 2), F(-1, 3)
        outer_series = program_quotients(exact_variables((a, b), 5))[0]
        outer_oracle = program_quotients(oracle_variables((a, b), 5))[0]
        u, v = exact_variables((F(0), F(0)), 5)
        got = outer_series.substitute([u * u + v, u - v * v * u])
        uo, vo = oracle_variables((F(0), F(0)), 5)
        want = so.poly_compose(
            outer_oracle.poly,
            [(uo * uo + vo).poly, (uo - vo * vo * uo).poly],
            5,
            dimension=2,
        )
        self.assertEqual(got.coefficients(), want)

    def test_truncate_to_lower_orders_and_boxes(self) -> None:
        """Check ``truncate`` against the oracle filtered by degree and box."""
        centre = (F(1, 2), F(-1, 3), F(2, 5))
        series = program_composite(exact_variables(centre, 5))
        oracle = program_composite(oracle_variables(centre, 5))
        for order in range(0, 6):
            with self.subTest(order=order):
                got = series.truncate(order)
                want = {k: v for k, v in oracle.poly.items() if sum(k) <= order}
                self.assertEqual(got.coefficients(), want)
                self.assertEqual(got.order, order)
                self.assertEqual(got.basis, monomial_basis(3, order))
        for order, caps in [(4, (1, 2, 3)), (3, (0, 3, 1)), (5, (5, 5, 1))]:
            with self.subTest(order=order, caps=caps):
                got = series.truncate(order, max_degrees=caps)
                clipped = tuple(min(c, order) for c in caps)
                want = {
                    k: v
                    for k, v in oracle.poly.items()
                    if sum(k) <= order and in_box(k, clipped)
                }
                self.assertEqual(got.coefficients(), want)
        self.assertIs(series.truncate(5), series)
        with self.assertRaises(ValueError):
            series.truncate(6)
        with self.assertRaises(ValueError):
            series.truncate(-1)
        with self.assertRaises(TypeError):
            series.truncate(2.0)


# ---------------------------------------------------------------------------
# 10. Taylor maps
# ---------------------------------------------------------------------------


def map_f2(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return a map from the plane to the plane with a rational image."""
    x, y = v
    return (x * y + 1 + x * x, (x - y * y) / (1 + x * x))


def map_g2(w: Sequence[Any]) -> tuple[Any, ...]:
    """Return a plane map that does not commute with ``map_f2``."""
    u, t = w
    return (u * t * t - u / (2 + t) + u**3, (u - t) * (u + 2 * t) + t / (1 + u * u))


def map_h2(w: Sequence[Any]) -> tuple[Any, ...]:
    """Return a third plane map for the associativity check."""
    p, q = w
    return (p * q - p + 2 * q * q, p**2 / (3 + q))


def map_f3(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return a map from the plane to space."""
    x, y = v
    return (x + y * y, x * y - 2, y / (1 + x * x))


def map_g3(w: Sequence[Any]) -> tuple[Any, ...]:
    """Return a map from space to the plane."""
    a, b, c = w
    return (a * b - c * c * a, a + 3 * b * c)


def map_fa(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return a plane map that vanishes at the origin."""
    x, y = v
    return (x + x * y + y**3, 2 * y - x * x)


def map_ga(v: Sequence[Any]) -> tuple[Any, ...]:
    """Return another plane map that vanishes at the origin."""
    x, y = v
    return (x * x + y, x - 3 * y * y * x + y * y)


class TestTaylorMaps(SeriesCase):
    """Taylor maps: expansion, derivatives, evaluation and composition."""

    C2 = (F(1, 2), F(1, 3))
    C3 = (F(-1, 3), F(2, 5))

    def expand(
        self, function: Callable[..., Any], centre: Sequence[Any], order: int
    ) -> TaylorMap:
        """Return the exact Taylor map of a program."""
        return taylor_expand(function, centre, order, exact=True)

    def assert_map_matches(
        self, taylor: TaylorMap, oracle: Sequence[OraclePoly], label: str = ""
    ) -> None:
        """Check every component of a map against oracle polynomials."""
        self.assertEqual(len(taylor), len(oracle), label)
        for k, (s, o) in enumerate(zip(taylor.components, oracle, strict=True)):
            self.assert_matches_oracle(s, o, f"{label} component {k}")

    def test_expansion_equals_the_oracle_and_describes_the_map(self) -> None:
        """Check ``taylor_expand`` and the description of the map."""
        for order in (0, 1, 3, 5):
            with self.subTest(order=order):
                fm = self.expand(map_f2, self.C2, order)
                self.assert_map_matches(fm, map_f2(oracle_variables(self.C2, order)))
                self.assertEqual(fm.center, self.C2)
                self.assertEqual(fm.order, order)
                self.assertEqual(fm.input_dimension, 2)
                self.assertEqual(fm.output_dimension, 2)
                self.assertTrue(fm.exact)
                self.assertEqual(fm.basis, monomial_basis(2, order))
                x, y = self.C2
                self.assertEqual(
                    fm.image, (x * y + 1 + x * x, (x - y * y) / (1 + x * x))
                )
                self.assertIs(fm[0], fm.components[0])
        space = self.expand(map_f3, self.C3, 3)
        self.assertEqual(space.output_dimension, 3)
        self.assertEqual(space.input_dimension, 2)

    def test_constant_and_scalar_outputs(self) -> None:
        """Check a scalar output, a constant component and a nonsequence refusal."""
        scalar = taylor_expand(lambda v: v[0] * v[1], self.C2, 2, exact=True)
        self.assertEqual(len(scalar), 1)
        constant = taylor_expand(lambda v: (v[0], 7), self.C2, 2, exact=True)
        self.assertEqual(constant[1].coefficients(), {(0, 0): 7})
        with self.assertRaises(TypeError):
            taylor_expand(lambda v: "x", self.C2, 2, exact=True)
        with self.assertRaises(TypeError):
            taylor_expand(lambda v: (v[0], "x"), self.C2, 2, exact=True)

    def test_jacobian_and_derivative_tensors_are_raw_derivatives(self) -> None:
        """Check ``jacobian`` and ``derivative_tensor`` against hand values."""
        fm = self.expand(map_f2, self.C2, 4)
        x, y = self.C2
        q = 1 + x * x
        expected = (
            (y + 2 * x, x),
            ((q - (x - y * y) * 2 * x) / (q * q), -2 * y / q),
        )
        self.assertEqual(fm.jacobian(), expected)
        oracle = map_f2(oracle_variables(self.C2, 4))
        for k in range(0, 5):
            with self.subTest(order=k):
                tensors = fm.derivative_tensor(k)
                self.assertEqual(len(tensors), 2)
                for component, tensor in zip(oracle, tensors, strict=True):
                    want = {}
                    for alpha in so.graded_exponents(2, k):
                        if sum(alpha) == k:
                            value = so.raw_partial(component.poly, alpha)
                            if value != 0:
                                want[
                                    tuple(
                                        i for i, n in enumerate(alpha) for _ in range(n)
                                    )
                                ] = value
                    self.assertEqual(tensor, want)
        self.assertEqual(fm.derivative_tensor(2)[0], {(0, 0): F(2), (0, 1): F(1)})
        with self.assertRaises(ValueError):
            fm.derivative_tensor(5)

    def test_evaluation_matches_the_oracle_polynomials(self) -> None:
        """Check ``evaluate`` (a point) and ``evaluate_displacement`` exactly."""
        fm = self.expand(map_f2, self.C2, 5)
        oracle = map_f2(oracle_variables(self.C2, 5))
        for displacement in [(F(0), F(0)), (F(1, 5), F(-1, 7)), (F(-2, 9), F(1, 4))]:
            point = tuple(c + d for c, d in zip(self.C2, displacement, strict=True))
            want = tuple(so.poly_eval(o.poly, displacement) for o in oracle)
            with self.subTest(displacement=displacement):
                self.assertEqual(fm.evaluate_displacement(displacement), want)
                self.assertEqual(fm.evaluate(point), want)
        with self.assertRaises(ValueError):
            fm.evaluate((1, 2, 3))
        with self.assertRaises(TypeError):
            fm.evaluate("ab")

    def test_truncation_of_a_map(self) -> None:
        """Check ``truncate`` componentwise, with the centre kept."""
        fm = self.expand(map_f3, self.C3, 5)
        for order in range(0, 6):
            with self.subTest(order=order):
                got = fm.truncate(order)
                self.assertEqual(got.center, self.C3)
                self.assert_map_matches(got, map_f3(oracle_variables(self.C3, order)))
        with self.assertRaises(ValueError):
            fm.truncate(6)

    def test_composition_of_plane_maps_equals_the_oracle(self) -> None:
        """Check ``compose`` against direct oracle composition and ``poly_compose``."""
        for order in (0, 1, 2, 3, 4, 5):
            with self.subTest(order=order):
                fm = self.expand(map_f2, self.C2, order)
                gm = self.expand(map_g2, fm.image, order)
                composed = gm.compose(fm)
                self.assertEqual(composed.center, self.C2)
                direct = map_g2(map_f2(oracle_variables(self.C2, order)))
                self.assert_map_matches(composed, direct)
                inner = [
                    so.poly_sub(p.poly, so.poly_const(2, p.poly.get((0, 0), 0)))
                    for p in map_f2(oracle_variables(self.C2, order))
                ]
                outer = map_g2(oracle_variables(fm.image, order))
                for component, o in zip(composed.components, outer, strict=True):
                    self.assertEqual(
                        component.coefficients(),
                        so.poly_compose(o.poly, inner, order, dimension=2),
                    )

    def test_composition_through_space_equals_the_oracle(self) -> None:
        """Check ``R^2 -> R^3 -> R^2`` with the outer map centred at the image."""
        for order in (1, 2, 3, 5):
            with self.subTest(order=order):
                fm = self.expand(map_f3, self.C3, order)
                gm = self.expand(map_g3, fm.image, order)
                composed = gm.compose(fm)
                self.assertEqual(composed.input_dimension, 2)
                self.assertEqual(composed.output_dimension, 2)
                direct = map_g3(map_f3(oracle_variables(self.C3, order)))
                self.assert_map_matches(composed, direct)

    def test_composed_map_equals_the_expansion_of_the_composite_program(self) -> None:
        """Check ``expand(g).compose(expand(f)) == expand(g o f)`` term by term."""
        for order in (2, 4):
            with self.subTest(order=order):
                fm = self.expand(map_f2, self.C2, order)
                gm = self.expand(map_g2, fm.image, order)
                together = self.expand(lambda v: map_g2(map_f2(v)), self.C2, order)
                composed = gm.compose(fm)
                for a, b in zip(composed.components, together.components, strict=True):
                    self.assertTrue(a.same_terms(b))
                self.assertEqual(composed.center, together.center)

    def test_composition_is_associative(self) -> None:
        """Check ``(h o g) o f == h o (g o f)`` and the oracle triple composition."""
        for order in (2, 3, 5):
            with self.subTest(order=order):
                fm = self.expand(map_f2, self.C2, order)
                gm = self.expand(map_g2, fm.image, order)
                hm = self.expand(map_h2, gm.image, order)
                left = hm.compose(gm).compose(fm)
                right = hm.compose(gm.compose(fm))
                for a, b in zip(left.components, right.components, strict=True):
                    self.assertTrue(a.same_terms(b))
                triple = map_h2(map_g2(map_f2(oracle_variables(self.C2, order))))
                self.assert_map_matches(left, triple)

    def test_composition_order_matters(self) -> None:
        """Check ``g o f`` against ``f o g`` for maps that vanish at the origin."""
        zero = (F(0), F(0))
        for order in (2, 3, 4):
            with self.subTest(order=order):
                fa = self.expand(map_fa, zero, order)
                ga = self.expand(map_ga, zero, order)
                one = ga.compose(fa)
                other = fa.compose(ga)
                self.assert_map_matches(
                    one, map_ga(map_fa(oracle_variables(zero, order)))
                )
                self.assert_map_matches(
                    other, map_fa(map_ga(oracle_variables(zero, order)))
                )
                self.assertFalse(
                    all(
                        a.same_terms(b)
                        for a, b in zip(one.components, other.components, strict=True)
                    )
                )

    def test_identity_map_is_neutral(self) -> None:
        """Check that composing with the identity on either side changes nothing."""
        for order in (1, 3, 4):
            with self.subTest(order=order):
                fm = self.expand(map_f2, self.C2, order)
                before = self.expand(lambda v: tuple(v), fm.image, order).compose(fm)
                after = fm.compose(self.expand(lambda v: tuple(v), self.C2, order))
                for original, a, b in zip(
                    fm.components, before.components, after.components, strict=True
                ):
                    self.assertTrue(a.same_terms(original))
                    self.assertTrue(b.same_terms(original))
                self.assertEqual(before.center, self.C2)

    def test_composition_order_is_the_lower_of_the_two(self) -> None:
        """Check that orders 3 and 5 compose to order 3 in either arrangement."""
        for outer_order, inner_order in [(3, 5), (5, 3), (4, 4)]:
            with self.subTest(orders=(outer_order, inner_order)):
                fm = self.expand(map_f2, self.C2, inner_order)
                gm = self.expand(map_g2, fm.image, outer_order)
                composed = gm.compose(fm)
                order = min(outer_order, inner_order)
                self.assertEqual(composed.order, order)
                self.assert_map_matches(
                    composed, map_g2(map_f2(oracle_variables(self.C2, order)))
                )

    def test_composition_refuses_mismatched_centres_and_kinds(self) -> None:
        """Check the documented errors of ``compose`` and the tolerance."""
        fm = self.expand(map_f2, self.C2, 3)
        wrong = self.expand(map_g2, (fm.image[0] + F(1, 1000), fm.image[1]), 3)
        with self.assertRaises(ValueError):
            wrong.compose(fm)
        with self.assertRaises(ValueError):
            wrong.compose(fm, tolerance=F(1, 10**6))
        accepted = wrong.compose(fm, tolerance=F(1, 100))
        self.assertEqual(accepted.center, self.C2)
        with self.assertRaises(ValueError):
            wrong.compose(fm, tolerance=-1)
        good = self.expand(map_g2, fm.image, 3)
        with self.assertRaises(ValueError):
            good.compose(self.expand(map_f3, self.C3, 3))
        with self.assertRaises(TypeError):
            good.compose(taylor_expand(lambda v: v, (0.0, 0.0), 3))
        with self.assertRaises(TypeError):
            good.compose("map")

    def test_map_construction_refusals(self) -> None:
        """Check the errors of the ``TaylorMap`` constructor."""
        x, y = exact_variables(self.C2, 3)
        with self.assertRaises(ValueError):
            TaylorMap(self.C2, [])
        with self.assertRaises(TypeError):
            TaylorMap(self.C2, [x, 1])
        with self.assertRaises(ValueError):
            TaylorMap(self.C2, [x, y.truncate(2)])
        with self.assertRaises(TypeError):
            TaylorMap(self.C2, [x, series_variables((0.5, 0.5), 3)[0]])
        with self.assertRaises(ValueError):
            TaylorMap((F(1),), [x, y])

    def test_float_jacobian_and_hessian_match_forward_autodiff(self) -> None:
        """Check float Jacobian and Hessian against forward AD."""

        def vector(v: Sequence[Any]) -> tuple[Any, ...]:
            """Return a smooth map from the plane to space."""
            return (
                admath.sin(v[0]) * v[1],
                v[0] + v[1] * v[1],
                admath.exp(v[0] - v[1]),
            )

        def scalar(v: Sequence[Any]) -> Any:
            """Return a smooth scalar function with mixed terms."""
            return admath.sin(v[0]) * admath.exp(v[1] * v[0]) + v[1] ** 3

        for centre in [(0.4, -0.3), (-1.1, 0.8)]:
            with self.subTest(centre=centre):
                fm = taylor_expand(vector, centre, 3)
                for got_row, want_row in zip(
                    fm.jacobian(), jacobian(vector, centre), strict=True
                ):
                    for got, want in zip(got_row, want_row, strict=True):
                        self.assertTrue(close(got, want, 1e-12))
                sm = taylor_expand(scalar, centre, 3)
                for got_row, want_row in zip(
                    sm[0].hessian(), hessian(scalar, centre), strict=True
                ):
                    for got, want in zip(got_row, want_row, strict=True):
                        self.assertTrue(close(got, want, 1e-12))

    def test_float_composition_matches_the_expansion_of_the_composite(self) -> None:
        """Check ``compose`` against direct expansion of ``g(f(x))`` for float maps."""

        def f(v: Sequence[Any]) -> tuple[Any, ...]:
            """Return a smooth map from the plane to space."""
            return (
                admath.sin(v[0]) * v[1],
                v[0] + v[1] * v[1],
                admath.exp(v[0] - v[1]),
            )

        def g(w: Sequence[Any]) -> tuple[Any, ...]:
            """Return a smooth map from space to the plane."""
            return (w[0] * w[1] + admath.cos(w[2]), w[2] / (2 + w[0]))

        centre = (0.4, -0.3)
        fm = taylor_expand(f, centre, 5)
        gm = taylor_expand(g, fm.image, 5)
        direct = taylor_expand(lambda v: g(f(v)), centre, 5)
        composed = gm.compose(fm)
        for a, b in zip(composed.components, direct.components, strict=True):
            for x, y in zip(
                a.dense_coefficients(), b.dense_coefficients(), strict=True
            ):
                self.assertTrue(close(x, y, 1e-11))
        with self.assertRaises(ValueError):
            taylor_expand(g, (0.0, 0.0, 1.0), 5).compose(fm)

    def test_truncation_error_scales_with_the_next_power_of_the_step(self) -> None:
        """Check that halving the step divides the error by more than ``2^p``.

        The expected ratio is near ``2^(p + 1)``; the bounds 5, 10 and 20 lie
        between ``2^p`` and ``2^(p + 1)`` for the orders 2, 3 and 4.
        """

        def f(v: Sequence[Any]) -> Any:
            """Return a smooth scalar function."""
            return admath.exp(v[0]) * admath.cos(v[1]) + admath.sin(v[0] * v[1])

        centre = (0.3, -0.2)
        direction = (0.6, -0.8)
        for order, low in [(2, 5.0), (3, 10.0), (4, 20.0)]:
            with self.subTest(order=order):
                fm = taylor_expand(f, centre, order)
                errors = []
                for step in (0.1, 0.05):
                    point = tuple(
                        c + step * d for c, d in zip(centre, direction, strict=True)
                    )
                    exact = f(point)
                    errors.append(abs(fm.evaluate(point)[0] - exact))
                # a dropped term of degree p would give a ratio near 2^p
                self.assertGreater(errors[0] / errors[1], low)


# ---------------------------------------------------------------------------
# 11. Moments of Taylor polynomials
# ---------------------------------------------------------------------------

COVARIANCE = ((F(2), F(1, 2)), (F(1, 2), F(3)))


@cache
def stein_moment(a: int, b: int) -> Fraction:
    """Return ``E[x^a y^b]`` of the zero-mean Gaussian by Stein's recursion.

    ``E[x g(x, y)] = S_xx E[dg/dx] + S_xy E[dg/dy]``, and the same for ``y``.
    """
    if a < 0 or b < 0:
        return F(0)
    if a == 0 and b == 0:
        return F(1)
    if a > 0:
        return (a - 1) * COVARIANCE[0][0] * stein_moment(a - 2, b) + b * COVARIANCE[0][
            1
        ] * stein_moment(a - 1, b - 1)
    return (b - 1) * COVARIANCE[1][1] * stein_moment(0, b - 2)


def moment_of(poly: dict[tuple[int, ...], Any]) -> Fraction:
    """Return the expectation of a polynomial of the Gaussian displacement."""
    return sum((F(c) * stein_moment(*alpha) for alpha, c in poly.items()), F(0))


class TestMomentsOfTaylorPolynomials(SeriesCase):
    """Raw Gaussian moments of the Taylor polynomial, as plain polynomial data."""

    @staticmethod
    def program(v: Sequence[Any]) -> Any:
        """Return a polynomial of degree 4 with mixed terms."""
        x, y = v
        return (x + 1) ** 2 * (y - 2) + x * y**3 - 3 * x**2 * y**2

    def test_isserlis_agrees_with_the_independent_recursion(self) -> None:
        """Check the oracle moments against Stein's recursion and hand values."""
        for alpha in so.graded_exponents(2, 6):
            self.assertEqual(
                so.isserlis_moment(alpha, COVARIANCE), stein_moment(*alpha)
            )
        self.assertEqual(so.isserlis_moment((2, 0), COVARIANCE), 2)
        self.assertEqual(so.isserlis_moment((1, 1), COVARIANCE), F(1, 2))
        self.assertEqual(so.isserlis_moment((2, 2), COVARIANCE), 2 * 3 + 2 * F(1, 4))

    def test_expectation_from_the_taylor_polynomial_equals_the_direct_expectation(
        self,
    ) -> None:
        """Check ``E[f(mu + X)]`` from series coefficients against the polynomial."""
        for centre in [(F(0), F(0)), (F(1, 3), F(-1, 2)), (F(-2), F(3, 5))]:
            with self.subTest(centre=centre):
                series = taylor_expand(self.program, centre, 6, exact=True)[0]
                direct = self.program(oracle_variables(centre, 6))
                self.assertEqual(series.coefficients(), direct.poly)
                from_series = sum(
                    (
                        c * so.isserlis_moment(alpha, COVARIANCE)
                        for alpha, c in series.coefficients().items()
                    ),
                    F(0),
                )
                self.assertEqual(from_series, moment_of(direct.poly))
                if centre == (F(0), F(0)):
                    # (x+1)^2 (y-2) -> -4 + 1 - 2; x y^3 -> 9/2; -3 x^2 y^2 -> -39/2
                    self.assertEqual(from_series, -20)

    def test_literal_gaussian_expectations(self) -> None:
        """Check ``E[(x + y)^2] = 6`` and ``E[x^2 y^2] = 13/2`` from the series."""
        square = taylor_expand(
            lambda v: (v[0] + v[1]) ** 2, (F(0), F(0)), 4, exact=True
        )[0]
        self.assertEqual(moment_of(square.coefficients()), 6)
        product = taylor_expand(
            lambda v: v[0] ** 2 * v[1] ** 2, (F(0), F(0)), 4, exact=True
        )[0]
        self.assertEqual(moment_of(product.coefficients()), F(13, 2))

    def test_second_order_expansion_gives_the_delta_method(self) -> None:
        """Check ``E[T2 f] = f(mu) + (1/2) tr(H S)`` for the order-2 polynomial."""
        centre = (F(1, 3), F(-1, 2))
        series = taylor_expand(self.program, centre, 2, exact=True)[0]
        hess = series.hessian()
        trace = sum(hess[i][j] * COVARIANCE[j][i] for i in range(2) for j in range(2))
        self.assertEqual(moment_of(series.coefficients()), series.value + trace / 2)


if __name__ == "__main__":
    unittest.main()
