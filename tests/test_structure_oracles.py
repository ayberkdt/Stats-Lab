"""Tests of the independent structure oracle module ``structure_oracles``.

The oracle is the reference against which a truncated power series library and
a sparse automatic-differentiation library are checked, so it is checked
itself: against products expanded by hand, against closed forms, against
literal examples that can be verified by eye, and against exact expansion of
its own verification problems with a tiny truncated-polynomial number type
defined here.
"""

from __future__ import annotations

import ast
import itertools
import math
import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path
from typing import Any

import structure_oracles as so

F = Fraction


class PolyNum:
    """A minimal truncated-polynomial number: ``+ - *`` and ``** int``.

    It wraps a polynomial in ``dim`` variables truncated at ``order`` and
    mixes with ``int`` and ``Fraction`` constants, which is all the polynomial
    problems of the oracle ask of a number type.
    """

    def __init__(self, dim: int, order: int, poly: so.Poly) -> None:
        """Store the dimension, the truncation order and the polynomial."""
        self.dim = dim
        self.order = order
        self.poly = poly

    @classmethod
    def var(cls, dim: int, order: int, index: int, center: Any) -> PolyNum:
        """Return the number ``center + x_index``."""
        return cls(dim, order, so.poly_var(dim, index, center))

    def _lift(self, other: Any) -> so.Poly:
        """Return the polynomial of ``other`` (a PolyNum or a rational constant)."""
        if isinstance(other, PolyNum):
            return other.poly
        return so.poly_const(self.dim, F(other))

    def __add__(self, other: Any) -> PolyNum:
        """Return ``self + other``."""
        return PolyNum(self.dim, self.order, so.poly_add(self.poly, self._lift(other)))

    __radd__ = __add__

    def __sub__(self, other: Any) -> PolyNum:
        """Return ``self - other``."""
        return PolyNum(self.dim, self.order, so.poly_sub(self.poly, self._lift(other)))

    def __rsub__(self, other: Any) -> PolyNum:
        """Return ``other - self``."""
        return PolyNum(self.dim, self.order, so.poly_sub(self._lift(other), self.poly))

    def __neg__(self) -> PolyNum:
        """Return ``-self``."""
        return PolyNum(self.dim, self.order, so.poly_scale(self.poly, -1))

    def __mul__(self, other: Any) -> PolyNum:
        """Return ``self * other`` truncated at the order."""
        product = so.poly_mul(self.poly, self._lift(other), self.order)
        return PolyNum(self.dim, self.order, product)

    __rmul__ = __mul__

    def __pow__(self, n: int) -> PolyNum:
        """Return ``self ** n`` for an integer ``n >= 0``."""
        return PolyNum(
            self.dim, self.order, so.poly_pow(self.poly, n, self.order, self.dim)
        )


def unit(dim: int, *indices: int) -> tuple[int, ...]:
    """Return the exponent tuple that counts each index of ``indices``."""
    return tuple(indices.count(i) for i in range(dim))


def expand_jacobian(problem: Any, point: list[F]) -> dict[tuple[int, int], F]:
    """Return every Jacobian entry at ``point`` by exact first-order expansion."""
    n = len(point)
    xs = [PolyNum.var(n, 1, i, point[i]) for i in range(n)]
    out: dict[tuple[int, int], F] = {}
    for i, value in enumerate(problem.function(xs)):
        for j in range(n):
            out[(i, j)] = so.raw_partial(value.poly, unit(n, j))
    return out


def expand_hessian(
    problem: Any, point: list[F]
) -> tuple[dict[int, F], dict[tuple[int, int], F]]:
    """Return the gradient and the full Hessian at ``point`` by exact expansion."""
    n = len(point)
    xs = [PolyNum.var(n, 2, i, point[i]) for i in range(n)]
    value = problem.function(xs)
    grad = {i: so.raw_partial(value.poly, unit(n, i)) for i in range(n)}
    hess = {
        (i, j): so.raw_partial(value.poly, unit(n, i, j))
        for i in range(n)
        for j in range(n)
    }
    return grad, hess


def rand_poly(dim: int, order: int, seed: int) -> so.Poly:
    """Return a seeded polynomial with every monomial of degree <= order."""
    exps = so.graded_exponents(dim, order)
    values = so.seeded_rational_point(len(exps), seed)
    return so.poly_clean(dict(zip(exps, values, strict=True)))


# ---------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------


class PolynomialArithmeticTests(unittest.TestCase):
    """Exact truncated polynomial arithmetic against hand expansions."""

    def test_square_of_one_plus_x_plus_y(self) -> None:
        """(1 + x + y)^2 = 1 + 2x + 2y + x^2 + 2xy + y^2, cut at order 2 and 1."""
        p = {(0, 0): F(1), (1, 0): F(1), (0, 1): F(1)}
        full = {
            (0, 0): F(1),
            (1, 0): F(2),
            (0, 1): F(2),
            (2, 0): F(1),
            (1, 1): F(2),
            (0, 2): F(1),
        }
        self.assertEqual(so.poly_mul(p, p, 2), full)
        self.assertEqual(
            so.poly_mul(p, p, 1), {(0, 0): F(1), (1, 0): F(2), (0, 1): F(2)}
        )
        self.assertEqual(so.poly_mul(p, p, 0), {(0, 0): F(1)})
        # the full square (order 4) keeps nothing above degree 2
        self.assertEqual(so.poly_mul(p, p, 4), full)

    def test_cube_by_repeated_multiplication(self) -> None:
        """(1 + x)^3 = 1 + 3x + 3x^2 + x^3 and the power of zero."""
        p = {(0,): F(1), (1,): F(1)}
        self.assertEqual(
            so.poly_pow(p, 3, 5), {(0,): F(1), (1,): F(3), (2,): F(3), (3,): F(1)}
        )
        self.assertEqual(so.poly_pow(p, 0, 3), {(0,): F(1)})
        self.assertEqual(so.poly_pow({}, 2, 3), {})
        self.assertEqual(so.poly_pow({}, 0, 3, dimension=2), {(0, 0): F(1)})
        with self.assertRaises(ValueError):
            so.poly_pow(p, -1, 3)

    def test_add_sub_scale_clean(self) -> None:
        """Addition cancels to an absent key; scale and clean drop zeros."""
        p = {(1,): F(2), (0,): F(1)}
        q = {(1,): F(-2), (2,): F(3)}
        self.assertEqual(so.poly_add(p, q), {(0,): F(1), (2,): F(3)})
        self.assertEqual(so.poly_sub(p, p), {})
        self.assertEqual(so.poly_scale(p, F(1, 2)), {(1,): F(1), (0,): F(1, 2)})
        self.assertEqual(so.poly_scale(p, 0), {})
        self.assertEqual(so.poly_clean({(0,): F(0), (1,): F(1)}), {(1,): F(1)})
        self.assertEqual(so.poly_const(2, 0), {})
        self.assertEqual(so.poly_var(2, 1, 5), {(0, 0): F(5), (0, 1): F(1)})
        self.assertEqual(so.poly_var(2, 1), {(0, 1): F(1)})

    def test_associativity_and_distributivity(self) -> None:
        """Seeded polynomials: (pq)r = p(qr) and p(q+r) = pq + pr, order 4."""
        for seed in range(1, 6):
            p = rand_poly(2, 2, seed)
            q = rand_poly(2, 2, seed + 10)
            r = rand_poly(2, 2, seed + 20)
            order = 4
            left = so.poly_mul(so.poly_mul(p, q, order), r, order)
            right = so.poly_mul(p, so.poly_mul(q, r, order), order)
            self.assertEqual(left, right)
            self.assertEqual(
                so.poly_mul(p, so.poly_add(q, r), order),
                so.poly_add(so.poly_mul(p, q, order), so.poly_mul(p, r, order)),
            )
            self.assertEqual(so.poly_mul(p, q, order), so.poly_mul(q, p, order))

    def test_truncation_commutes_with_multiplication(self) -> None:
        """Truncating the factors first changes nothing: the order-2 product."""
        p = rand_poly(2, 3, 7)
        q = rand_poly(2, 3, 8)
        direct = so.poly_mul(p, q, 2)
        cut = so.poly_mul(so.poly_mul(p, {(0, 0): F(1)}, 2), q, 2)
        self.assertEqual(direct, cut)
        self.assertTrue(all(sum(k) <= 2 for k in direct))

    def test_inverse_times_polynomial_is_one(self) -> None:
        """The product of p and 1/p is 1 truncated, for seeded p with c0 nonzero."""
        for seed in range(1, 6):
            p = rand_poly(2, 3, seed)
            p[(0, 0)] = F(2) + seed  # a nonzero constant term
            inv = so.poly_inverse(p, 4)
            self.assertEqual(so.poly_mul(p, inv, 4), {(0, 0): F(1)})

    def test_inverse_literal_and_errors(self) -> None:
        """1/(1-x) = 1 + x + x^2 + x^3; 1/(2+x) = 1/2 - x/4 + x^2/8; zero constant."""
        one_minus_x = {(0,): F(1), (1,): F(-1)}
        self.assertEqual(
            so.poly_inverse(one_minus_x, 3),
            {(0,): F(1), (1,): F(1), (2,): F(1), (3,): F(1)},
        )
        self.assertEqual(
            so.poly_inverse({(0,): F(2), (1,): F(1)}, 2),
            {(0,): F(1, 2), (1,): F(-1, 4), (2,): F(1, 8)},
        )
        with self.assertRaises(ValueError):
            so.poly_inverse({(1,): F(1)}, 3)
        with self.assertRaises(ValueError):
            so.poly_inverse({}, 3)

    def test_division(self) -> None:
        """(x + y) / (1 - x) = (x + y) (1 + x + x^2) cut at order 2."""
        num = {(1, 0): F(1), (0, 1): F(1)}
        den = {(0, 0): F(1), (1, 0): F(-1)}
        expected = {(1, 0): F(1), (0, 1): F(1), (2, 0): F(1), (1, 1): F(1)}
        self.assertEqual(so.poly_div(num, den, 2), expected)

    def test_compose_hand_expanded(self) -> None:
        """y0 y1 + y0^2 with y0 = 1 + x, y1 = x + y is 1 + 3x + y + 2x^2 + xy."""
        outer = {(1, 1): F(1), (2, 0): F(1)}
        inners = [{(0, 0): F(1), (1, 0): F(1)}, {(1, 0): F(1), (0, 1): F(1)}]
        full = {
            (0, 0): F(1),
            (1, 0): F(3),
            (0, 1): F(1),
            (2, 0): F(2),
            (1, 1): F(1),
        }
        self.assertEqual(so.poly_compose(outer, inners, 2), full)
        self.assertEqual(
            so.poly_compose(outer, inners, 1),
            {(0, 0): F(1), (1, 0): F(3), (0, 1): F(1)},
        )

    def test_compose_identity_and_chain(self) -> None:
        """Composing with the identity map is truncation; composition is associative."""
        outer = rand_poly(2, 3, 3)
        ident = [so.poly_var(2, 0), so.poly_var(2, 1)]
        self.assertEqual(
            so.poly_compose(outer, ident, 2), so.poly_mul(outer, {(0, 0): F(1)}, 2)
        )
        f = rand_poly(2, 2, 4)
        g = [
            so.poly_add(rand_poly(2, 2, 5), {}),
            so.poly_add(rand_poly(2, 2, 6), {}),
        ]
        h = [so.poly_scale(rand_poly(2, 1, 7), 1), so.poly_scale(rand_poly(2, 1, 8), 1)]
        for poly in h:
            poly.pop((0, 0), None)  # inner functions with no constant term
        for poly in g:
            poly.pop((0, 0), None)
        order = 4
        lhs = so.poly_compose(so.poly_compose(f, g, order), h, order)
        rhs = so.poly_compose(f, [so.poly_compose(gi, h, order) for gi in g], order)
        self.assertEqual(lhs, rhs)
        with self.assertRaises(ValueError):
            so.poly_compose({(1,): F(1)}, ident, 2)

    def test_derivative_and_integral(self) -> None:
        """d/dx of the integral gives back p; the integral of d/dx drops x = 0."""
        p = rand_poly(2, 3, 11)
        for index in (0, 1):
            integral = so.poly_integral(p, index, 4)
            self.assertEqual(so.poly_derivative(integral, index), p)
            low = so.poly_integral(p, index, 2)
            cut = {k: v for k, v in p.items() if sum(k) <= 1}
            self.assertEqual(so.poly_derivative(low, index), cut)
            back = so.poly_integral(so.poly_derivative(p, index), index, 4)
            at_zero = {k: v for k, v in p.items() if k[index] == 0}
            self.assertEqual(so.poly_add(back, at_zero), p)
        self.assertEqual(so.poly_derivative({(3, 1): F(5)}, 0), {(2, 1): F(15)})
        self.assertEqual(so.poly_integral({(2, 0): F(3)}, 0, 5), {(3, 0): F(1)})

    def test_eval_and_raw_partial(self) -> None:
        """poly_eval with 0^0 = 1; raw_partial equals the derivative at the origin."""
        p = {(2, 1): F(3), (0, 0): F(4), (1, 0): F(-2)}
        self.assertEqual(so.poly_eval(p, [F(2), F(1, 2)]), F(3) * 4 / 2 + 4 - 4)
        self.assertEqual(so.poly_eval(p, [F(0), F(7)]), F(4))
        self.assertEqual(so.raw_partial(p, (2, 1)), F(6))
        self.assertEqual(so.raw_partial(p, (1, 0)), F(-2))
        self.assertEqual(so.raw_partial(p, (0, 3)), F(0))
        d = so.poly_derivative(so.poly_derivative(so.poly_derivative(p, 0), 0), 1)
        self.assertEqual(so.poly_eval(d, [0, 0]), so.raw_partial(p, (2, 1)))

    def test_univariate_taylor_composition(self) -> None:
        """Compose g with taylor coefficients: 1/(1-t) and 1/s at c0 = 2."""
        inner = {(1, 0): F(1), (0, 1): F(2)}
        geometric = so.poly_from_univariate_taylor([F(1)] * 6, inner, 4)
        one_minus = so.poly_sub({(0, 0): F(1)}, inner)
        self.assertEqual(so.poly_clean(geometric), so.poly_inverse(one_minus, 4))
        inner2 = {(0, 0): F(2), (1, 0): F(1), (0, 1): F(-1)}
        taylor = [F((-1) ** k, 2 ** (k + 1)) for k in range(6)]
        recip = so.poly_from_univariate_taylor(taylor, inner2, 4)
        self.assertEqual(so.poly_clean(recip), so.poly_inverse(inner2, 4))

    def test_univariate_taylor_with_mpmath_values(self) -> None:
        """Taylor entries of another number type pass through without cleaning."""
        try:
            import mpmath
        except ImportError:  # pragma: no cover - optional dependency
            self.skipTest("mpmath is not installed")
        mpmath.mp.dps = 30
        taylor = [mpmath.mpf(1) / math.factorial(k) for k in range(6)]  # exp at 0
        inner = {(1,): F(1, 2), (2,): F(1, 3)}
        out = so.poly_from_univariate_taylor(taylor, inner, 3)
        # t = x/2 + x^2/3 and exp(t) = 1 + t + t^2/2 + t^3/6 + ...:
        # x^2: 1/3 + (1/2)^2/2 = 11/24; x^3: (2 (1/2)(1/3))/2 + (1/2)^3/6
        # = 1/6 + 1/48 = 3/16.
        self.assertTrue(abs(out[(2,)] - mpmath.mpf(11) / 24) < mpmath.mpf(10) ** -25)
        self.assertTrue(abs(out[(3,)] - mpmath.mpf(3) / 16) < mpmath.mpf(10) ** -25)
        self.assertIsInstance(out[(1,)], type(taylor[0]))


class ClosedFormTests(unittest.TestCase):
    """The closed-form families against direct polynomial computations."""

    def test_geometric_2d(self) -> None:
        """1/(1 - a x - b y) from the formula equals the series inverse."""
        for a, b in [(F(1), F(1)), (F(2), F(-3)), (F(1, 2), F(3, 5))]:
            order = 5
            closed = so.geometric_2d(a, b, order)
            direct = so.poly_inverse({(0, 0): F(1), (1, 0): -a, (0, 1): -b}, order)
            self.assertEqual(closed, direct)
        self.assertEqual(so.geometric_2d(1, 1, 2)[(1, 1)], F(2))
        self.assertEqual(
            so.geometric_2d(0, 3, 2), {(0, 0): F(1), (0, 1): F(3), (0, 2): F(9)}
        )

    def test_binomial_power(self) -> None:
        """(1 + x_1 + ... + x_d)^n against repeated multiplication."""
        for d, n, order in [(1, 4, 6), (2, 3, 2), (3, 5, 3), (2, 2, 4), (3, 0, 2)]:
            base = {(0,) * d: F(1)}
            for i in range(d):
                base[unit(d, i)] = F(1)
            self.assertEqual(
                so.binomial_power(n, d, order), so.poly_pow(base, n, order), (d, n)
            )
        self.assertEqual(so.binomial_power(2, 2, 2)[(1, 1)], F(2))
        with self.assertRaises(ValueError):
            so.binomial_power(-1, 2, 2)

    def test_exp_linear_rational_part(self) -> None:
        """exp(w . x): the formula, a finite-sum product and the Taylor route."""
        w = [F(1, 2), F(-3), F(2, 3)]
        order = 4
        closed = so.exp_linear_rational_part(w, order)
        # independent finite sum: the product of three univariate series
        for alpha, value in closed.items():
            expected = F(1)
            for wi, ai in zip(w, alpha, strict=True):
                expected *= wi**ai / math.factorial(ai)
            self.assertEqual(value, expected)
        inner = {unit(3, i): w[i] for i in range(3)}
        taylor = [F(1, math.factorial(k)) for k in range(order + 1)]
        route = so.poly_from_univariate_taylor(taylor, inner, order)
        self.assertEqual(so.poly_clean(route), closed)
        self.assertEqual(closed[(2, 0, 0)], F(1, 8))

    def test_monomial_count_and_graded_exponents(self) -> None:
        """C(d+p, p) matches the list length; literal lists for (2, 2) and (3, 2)."""
        for d in range(0, 5):
            for p in range(0, 5):
                self.assertEqual(
                    so.monomial_count(d, p), len(so.graded_exponents(d, p)), (d, p)
                )
        self.assertEqual(
            so.graded_exponents(2, 2),
            [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2)],
        )
        self.assertEqual(
            so.graded_exponents(3, 2),
            [
                (0, 0, 0),
                (1, 0, 0),
                (0, 1, 0),
                (0, 0, 1),
                (2, 0, 0),
                (1, 1, 0),
                (1, 0, 1),
                (0, 2, 0),
                (0, 1, 1),
                (0, 0, 2),
            ],
        )
        self.assertEqual(so.graded_exponents(0, 3), [()])
        self.assertEqual(so.monomial_count(2, 2), 6)
        self.assertEqual(so.monomial_count(3, 2), 10)


class IsserlisTests(unittest.TestCase):
    """Gaussian moments against literal known values."""

    def test_univariate_moments(self) -> None:
        """E[x^2] = s, E[x^4] = 3 s^2, E[x^6] = 15 s^3 and odd moments vanish."""
        s = F(7, 3)
        cov = [[s]]
        self.assertEqual(so.isserlis_moment((0,), cov), F(1))
        self.assertEqual(so.isserlis_moment((2,), cov), s)
        self.assertEqual(so.isserlis_moment((4,), cov), 3 * s**2)
        self.assertEqual(so.isserlis_moment((6,), cov), 15 * s**3)
        for k in (1, 3, 5):
            self.assertEqual(so.isserlis_moment((k,), cov), F(0))

    def test_bivariate_and_quadrivariate(self) -> None:
        """E[x^2 y^2] and E[x y z w] as sums over pairings."""
        sxx, syy, sxy = F(2), F(3), F(1, 2)
        cov2 = [[sxx, sxy], [sxy, syy]]
        self.assertEqual(so.isserlis_moment((2, 2), cov2), sxx * syy + 2 * sxy**2)
        self.assertEqual(so.isserlis_moment((1, 1), cov2), sxy)
        self.assertEqual(so.isserlis_moment((1, 2), cov2), F(0))
        c = [
            [F(2), F(1), F(0), F(1, 2)],
            [F(1), F(3), F(1, 3), F(0)],
            [F(0), F(1, 3), F(1), F(2)],
            [F(1, 2), F(0), F(2), F(5)],
        ]
        expected = c[0][1] * c[2][3] + c[0][2] * c[1][3] + c[0][3] * c[1][2]
        self.assertEqual(so.isserlis_moment((1, 1, 1, 1), c), expected)
        self.assertEqual(so.isserlis_moment((1, 1, 1), c[:3]), F(0))
        # E[x^3 y] = 3 sxx sxy
        self.assertEqual(so.isserlis_moment((3, 1), cov2), 3 * sxx * sxy)


# ---------------------------------------------------------------------------
# Part B
# ---------------------------------------------------------------------------

P4 = [{1}, {0, 2}, {1, 3}, {2}]
C4 = [{1, 3}, {0, 2}, {1, 3}, {0, 2}]
C5 = [{(i - 1) % 5, (i + 1) % 5} for i in range(5)]
K4 = [{j for j in range(4) if j != i} for i in range(4)]
TRIANGLE = [{1, 2}, {0, 2}, {0, 1}]
K23 = [{2, 3, 4}, {2, 3, 4}, {0, 1}, {0, 1}, {0, 1}]
STAR3 = [{1, 2, 3}, {0}, {0}, {0}]


class ColoringValidatorTests(unittest.TestCase):
    """Validators on literal positive and negative examples."""

    def test_path_two_coloring(self) -> None:
        """P4 colored (0,1,0,1): proper and acyclic but not a star coloring."""
        colors = [0, 1, 0, 1]
        self.assertTrue(so.is_proper_coloring(P4, colors))
        self.assertTrue(so.is_acyclic_coloring(P4, colors))
        self.assertFalse(so.is_star_coloring(P4, colors))
        self.assertFalse(so.is_distance2_coloring(P4, colors))
        self.assertTrue(so.is_star_coloring(P4, [0, 1, 0, 2]))
        self.assertTrue(so.is_distance2_coloring(P4, [0, 1, 2, 0]))
        self.assertFalse(so.is_proper_coloring(P4, [0, 0, 1, 1]))

    def test_four_cycle(self) -> None:
        """C4 colored (0,1,0,1) is proper but not acyclic; (0,1,2,1) is star."""
        self.assertTrue(so.is_proper_coloring(C4, [0, 1, 0, 1]))
        self.assertFalse(so.is_acyclic_coloring(C4, [0, 1, 0, 1]))
        self.assertFalse(so.is_star_coloring(C4, [0, 1, 0, 1]))
        self.assertTrue(so.is_acyclic_coloring(C4, [0, 1, 2, 1]))
        self.assertTrue(so.is_star_coloring(C4, [0, 1, 2, 1]))

    def test_triangle_and_star_graph(self) -> None:
        """A triangle needs three colors; K_{1,3} needs four for distance 2."""
        self.assertFalse(so.is_proper_coloring(TRIANGLE, [0, 1, 0]))
        self.assertTrue(so.is_proper_coloring(TRIANGLE, [0, 1, 2]))
        self.assertEqual(so.chromatic_number(TRIANGLE), 3)
        self.assertTrue(so.is_proper_coloring(STAR3, [0, 1, 1, 1]))
        self.assertFalse(so.is_distance2_coloring(STAR3, [0, 1, 1, 1]))
        self.assertTrue(so.is_distance2_coloring(STAR3, [0, 1, 2, 3]))
        self.assertTrue(so.is_star_coloring(STAR3, [0, 1, 1, 1]))

    def test_malformed_colorings_are_rejected(self) -> None:
        """A wrong length or a negative color is not a coloring."""
        self.assertFalse(so.is_proper_coloring(P4, [0, 1, 0]))
        self.assertFalse(so.is_proper_coloring(P4, [0, 1, 0, -1]))
        self.assertFalse(so.is_structurally_orthogonal_partition([[0, 1]], 2, [0]))

    def test_structurally_orthogonal_partition(self) -> None:
        """False exactly when two same-colored columns share a row."""
        rows = [[0, 1], [1, 2], [3]]
        self.assertTrue(so.is_structurally_orthogonal_partition(rows, 4, [0, 1, 0, 0]))
        self.assertFalse(so.is_structurally_orthogonal_partition(rows, 4, [0, 0, 1, 0]))
        self.assertFalse(so.is_structurally_orthogonal_partition(rows, 4, [0, 1, 1, 0]))

    def test_chromatic_numbers(self) -> None:
        """C5 is 3, K4 is 4, a bipartite graph is 2, an edgeless graph is 1."""
        self.assertEqual(so.chromatic_number(C5), 3)
        self.assertEqual(so.chromatic_number(K4), 4)
        self.assertEqual(so.chromatic_number(K23), 2)
        self.assertEqual(so.chromatic_number(C4), 2)
        self.assertEqual(so.chromatic_number(P4), 2)
        self.assertEqual(so.chromatic_number([set(), set(), set()]), 1)
        self.assertEqual(so.chromatic_number([]), 0)
        with self.assertRaises(ValueError):
            so.chromatic_number([set() for _ in range(13)])

    def test_intersection_and_adjacency_graphs(self) -> None:
        """Literal column/row intersection graphs and the symmetric adjacency."""
        rows = [[0, 1], [1, 2], [3]]
        self.assertEqual(
            so.column_intersection_graph(rows, 4), [{1}, {0, 2}, {1}, set()]
        )
        self.assertEqual(so.row_intersection_graph(rows, 4), [{1}, {0}, set()])
        self.assertEqual(
            so.adjacency_graph([[0, 1], [0, 1, 2], [1]]), [{1}, {0, 2}, {1}]
        )
        with self.assertRaises(ValueError):
            so.adjacency_graph([[0, 1], [1]])

    def test_validator_relations_on_seeded_graphs(self) -> None:
        """Star => acyclic => proper; star equals 'bicolored components are stars'."""
        rng = random.Random(20260101)
        seen_star = seen_acyclic_not_star = seen_proper_not_acyclic = False
        for seed in range(1, 40):
            graph = so.seeded_graph(7, 8, seed)
            for _ in range(60):
                colors = [rng.randrange(4) for _ in range(7)]
                proper = so.is_proper_coloring(graph, colors)
                acyclic = so.is_acyclic_coloring(graph, colors)
                star = so.is_star_coloring(graph, colors)
                if star:
                    self.assertTrue(acyclic)
                if acyclic:
                    self.assertTrue(proper)
                self.assertEqual(star, proper and self._bicolored_stars(graph, colors))
                seen_star |= star
                seen_acyclic_not_star |= acyclic and not star
                seen_proper_not_acyclic |= proper and not acyclic
        self.assertTrue(seen_star and seen_acyclic_not_star and seen_proper_not_acyclic)

    @staticmethod
    def _bicolored_stars(graph: list[set[int]], colors: list[int]) -> bool:
        """Return True iff every two-color component is a star (alternative form)."""
        for a, b in itertools.combinations(sorted(set(colors)), 2):
            vertices = {v for v in range(len(graph)) if colors[v] in (a, b)}
            unseen = set(vertices)
            while unseen:
                comp = {unseen.pop()}
                stack = list(comp)
                while stack:
                    v = stack.pop()
                    for w in graph[v] & vertices - comp:
                        comp.add(w)
                        unseen.discard(w)
                        stack.append(w)
                edges = sum(len(graph[v] & comp) for v in comp) // 2
                biggest = max(len(graph[v] & comp) for v in comp)
                if edges != len(comp) - 1:
                    return False
                if len(comp) > 2 and biggest != len(comp) - 1:
                    return False
        return True

    def test_orthogonal_partition_equals_proper_coloring_of_column_graph(self) -> None:
        """The definition from the rows agrees with distance-1 coloring of the graph."""
        rng = random.Random(7)
        positives = 0
        for seed in range(1, 30):
            rows = so.seeded_sparse_rows(5, 8, 2, seed)
            graph = so.column_intersection_graph(rows, 8)
            for _ in range(40):
                colors = [rng.randrange(4) for _ in range(8)]
                direct = so.is_structurally_orthogonal_partition(rows, 8, colors)
                self.assertEqual(direct, so.is_proper_coloring(graph, colors))
                positives += direct
        self.assertGreater(positives, 10)

    def test_direct_recovery_of_a_sparse_matrix(self) -> None:
        """Compress J S, recover J directly from a greedy valid coloring."""
        for seed in range(1, 8):
            m, n = 6, 9
            rows = so.seeded_sparse_rows(m, n, 3, seed)
            values = so.seeded_rational_point(m * 3, seed + 50)
            dense = [[F(0)] * n for _ in range(m)]
            for i, row in enumerate(rows):
                for k, j in enumerate(row):
                    dense[i][j] = values[3 * i + k] + 100  # nonzero entries
            graph = so.column_intersection_graph(rows, n)
            colors: list[int] = []
            for v in range(n):
                taken = {colors[u] for u in graph[v] if u < v}
                colors.append(next(c for c in itertools.count() if c not in taken))
            self.assertTrue(so.is_structurally_orthogonal_partition(rows, n, colors))
            seed_m = so.seed_matrix(colors)
            compressed = so.matmul(dense, seed_m)
            self.assertEqual(
                so.dense_jacobian_from_compressed_columns(rows, n, colors, compressed),
                dense,
            )

    def test_seed_matrix_and_matmul(self) -> None:
        """Literal seed matrix and exact product."""
        self.assertEqual(so.seed_matrix([0, 1, 0]), [[1, 0], [0, 1], [1, 0]])
        self.assertEqual(so.seed_matrix([0, 0], 3), [[1, 0, 0], [1, 0, 0]])
        a = [[F(1, 2), F(2)], [F(0), F(3)]]
        b = [[F(2), F(1)], [F(1, 3), F(1)]]
        self.assertEqual(so.matmul(a, b), [[F(1) + F(2, 3), F(5, 2)], [F(1), F(3)]])
        with self.assertRaises(ValueError):
            so.matmul([[1, 2, 3]], [[1], [2]])


class GeneratorTests(unittest.TestCase):
    """The deterministic generators."""

    def test_rational_points(self) -> None:
        """Values k/8 with |k| <= 12, repeatable, different for different seeds."""
        pts = so.seeded_rational_point(200, 3)
        self.assertEqual(pts, so.seeded_rational_point(200, 3))
        self.assertNotEqual(pts, so.seeded_rational_point(200, 4))
        for v in pts:
            self.assertEqual((v * 8).denominator, 1)
            self.assertLessEqual(abs(v * 8), 12)
        self.assertGreater(len(set(pts)), 15)
        # pinned from the pure-integer recurrence, identical on every platform
        self.assertEqual(
            so.seeded_rational_point(4, 1), [F(1, 4), F(9, 8), F(-5, 4), F(-3, 4)]
        )

    def test_sparse_rows_and_graphs(self) -> None:
        """Rows are sorted and distinct; graphs are simple, symmetric, exact size."""
        rows = so.seeded_sparse_rows(10, 6, 3, 9)
        self.assertEqual(rows, so.seeded_sparse_rows(10, 6, 3, 9))
        for row in rows:
            self.assertEqual(row, sorted(set(row)))
            self.assertEqual(len(row), 3)
            self.assertTrue(all(0 <= j < 6 for j in row))
        self.assertEqual(len(so.seeded_sparse_rows(2, 2, 5, 1)[0]), 2)
        graph = so.seeded_graph(8, 11, 5)
        self.assertEqual(sum(len(a) for a in graph), 22)
        for u, nbrs in enumerate(graph):
            self.assertNotIn(u, nbrs)
            for v in nbrs:
                self.assertIn(u, graph[v])
        with self.assertRaises(ValueError):
            so.seeded_graph(3, 4, 1)


# ---------------------------------------------------------------------------
# Part C
# ---------------------------------------------------------------------------

JACOBIAN_PROBLEMS = [
    ("diagonal-1", so.DiagonalProblem(1)),
    ("diagonal-5", so.DiagonalProblem(5)),
    ("tridiagonal-1", so.TridiagonalProblem(1)),
    ("tridiagonal-2", so.TridiagonalProblem(2)),
    ("tridiagonal-6", so.TridiagonalProblem(6)),
    ("banded-6-2-1", so.BandedProblem(6, 2, 1)),
    ("banded-5-0-2", so.BandedProblem(5, 0, 2)),
    ("banded-4-3-3", so.BandedProblem(4, 3, 3)),
    ("block-2-3", so.BlockDiagonalProblem(2, 3)),
    ("block-1-1", so.BlockDiagonalProblem(1, 1)),
    ("block-3-2", so.BlockDiagonalProblem(3, 2)),
    ("reaction-1", so.ReactionDiffusionProblem(1, F(1, 2), F(3, 10), F(2), F(5, 2))),
    ("reaction-4", so.ReactionDiffusionProblem(4, F(1, 2), F(3, 10), F(2), F(5, 2))),
    ("shooting-1", so.MultipleShootingProblem(1, F(1, 10))),
    ("shooting-3", so.MultipleShootingProblem(3, F(1, 5))),
    (
        "sensor-4",
        so.SensorNetworkProblem(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)]),
    ),
    ("arrowhead-1", so.ArrowheadProblem(1)),
    ("arrowhead-2", so.ArrowheadProblem(2)),
    ("arrowhead-5", so.ArrowheadProblem(5)),
]

HESSIAN_PROBLEMS = [
    ("rosenbrock-2", so.ChainedRosenbrock(2)),
    ("rosenbrock-5", so.ChainedRosenbrock(5)),
    ("arrow-1", so.ArrowFunction(1)),
    ("arrow-2", so.ArrowFunction(2)),
    ("arrow-5", so.ArrowFunction(5)),
    (
        "graph-cubic",
        so.GraphCubic(
            5, [(0, 1), (2, 1), (3, 4), (4, 0)], [F(1), F(-2), F(1, 2), F(3)]
        ),
    ),
    ("graph-cubic-no-edges", so.GraphCubic(3, [], [])),
    ("quartic-6-2", so.BandedQuartic(6, 2)),
    ("quartic-5-1", so.BandedQuartic(5, 1)),
    ("quartic-4-0", so.BandedQuartic(4, 0)),
    ("quartic-4-9", so.BandedQuartic(4, 9)),
]

SEEDS = range(1, 9)


class LiteralProblemValues(unittest.TestCase):
    """Function values worked out by hand for a few problems."""

    def test_diagonal_and_tridiagonal(self) -> None:
        """Diagonal at (2,3,1) and Broyden tridiagonal at (1,2,3), by hand."""
        self.assertEqual(
            so.DiagonalProblem(3).function([F(2), F(3), F(1)]), [F(6), F(21), F(-2)]
        )
        # F0 = 3-2+1-2*2 = -2, F1 = 6-8+1-1-2*3 = -8, F2 = 9-18+1-2 = -10
        self.assertEqual(
            so.TridiagonalProblem(3).function([F(1), F(2), F(3)]),
            [F(-2), F(-8), F(-10)],
        )

    def test_reaction_diffusion(self) -> None:
        """Two cells, d_u=1, d_v=2, a=3, b=5 at (u0,v0,u1,v1) = (1,2,3,4)."""
        problem = so.ReactionDiffusionProblem(2, F(1), F(2), F(3), F(5))
        # F0 = (3-1) + 3 - 6*1 + 1*2 = 1;  F1 = 2*(4-2) + 5 - 2 = 7
        # F2 = (1-3) + 3 - 6*3 + 9*4 = 19; F3 = 2*(2-4) + 15 - 36 = -25
        self.assertEqual(
            problem.function([F(1), F(2), F(3), F(4)]), [F(1), F(7), F(19), F(-25)]
        )
        self.assertEqual(problem.rows(), [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]])
        # a single cell has no Laplacian: F0 = a - (b+1) u + u^2 v
        single = so.ReactionDiffusionProblem(1, F(9), F(9), F(3), F(5))
        self.assertEqual(single.function([F(2), F(1)]), [F(3 - 12 + 4), F(10 - 4)])

    def test_literal_patterns(self) -> None:
        """Hand-written patterns for small instances."""
        self.assertEqual(so.TridiagonalProblem(3).rows(), [[0, 1], [0, 1, 2], [1, 2]])
        self.assertEqual(
            so.BandedProblem(4, 1, 2).rows(),
            [[0, 1, 2], [0, 1, 2, 3], [1, 2, 3], [2, 3]],
        )
        self.assertEqual(
            so.BlockDiagonalProblem(2, 2).rows(), [[0, 1], [0, 1], [2, 3], [2, 3]]
        )
        self.assertEqual(
            so.Bratu2DProblem(2, 2, 1).rows(),
            [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]],
        )
        self.assertEqual(
            so.MultipleShootingProblem(2, 1).rows(),
            [[0, 1, 3], [0, 1, 2, 4], [3, 4, 6], [3, 4, 5, 7]],
        )
        self.assertEqual(
            so.SensorNetworkProblem(3, [(0, 2), (1, 2)]).rows(),
            [[0, 1, 4, 5, 6], [2, 3, 4, 5, 6]],
        )
        self.assertEqual(so.ArrowheadProblem(3).rows(), [[0, 1, 2], [0, 1], [0, 2]])
        self.assertEqual(
            so.GraphCubic(3, [(0, 2)], [F(1)]).rows(), [[0, 2], [1], [0, 2]]
        )
        self.assertEqual(
            so.BandedQuartic(4, 1).rows(), [[0, 1], [0, 1, 2], [1, 2, 3], [2, 3]]
        )

    def test_bad_arguments(self) -> None:
        """Constructors reject malformed instances."""
        with self.assertRaises(ValueError):
            so.ChainedRosenbrock(1)
        with self.assertRaises(ValueError):
            so.SensorNetworkProblem(2, [(1, 1)])
        with self.assertRaises(ValueError):
            so.GraphCubic(2, [(0, 1)], [F(0)])
        with self.assertRaises(ValueError):
            so.GraphCubic(2, [(0, 1)], [])


class JacobianProblemTests(unittest.TestCase):
    """Analytic Jacobians and hand patterns against exact expansion."""

    def test_analytic_jacobian_equals_expansion(self) -> None:
        """Every structural entry equals the exact first-order coefficient."""
        for name, problem in JACOBIAN_PROBLEMS:
            for seed in SEEDS:
                point = so.seeded_rational_point(problem.n, seed)
                exact = expand_jacobian(problem, point)
                analytic = problem.jacobian(point)
                pattern = {(i, j) for i, row in enumerate(problem.rows()) for j in row}
                with self.subTest(problem=name, seed=seed):
                    self.assertEqual(set(analytic), pattern)
                    for key, value in analytic.items():
                        self.assertIsInstance(value, F)
                        self.assertEqual(value, exact[key], key)
                    for key, value in exact.items():
                        if key not in pattern:
                            self.assertEqual(value, 0, key)

    def test_pattern_is_union_of_nonzeros(self) -> None:
        """The hand pattern covers every nonzero and each entry is hit by some seed."""
        for name, problem in JACOBIAN_PROBLEMS:
            pattern = {(i, j) for i, row in enumerate(problem.rows()) for j in row}
            union: set[tuple[int, int]] = set()
            for seed in SEEDS:
                point = so.seeded_rational_point(problem.n, seed)
                nonzero = {
                    k for k, v in expand_jacobian(problem, point).items() if v != 0
                }
                with self.subTest(problem=name, seed=seed):
                    self.assertLessEqual(nonzero, pattern)
                union |= nonzero
            with self.subTest(problem=name):
                self.assertEqual(union, pattern)
                self.assertEqual(len(problem.rows()), problem.m)
                for row in problem.rows():
                    self.assertEqual(row, sorted(set(row)))
                    self.assertTrue(all(0 <= j < problem.n for j in row))

    def test_functions_agree_on_fractions_and_expansions(self) -> None:
        """The value of F on Fractions is the constant term of the expansion."""
        for name, problem in JACOBIAN_PROBLEMS:
            point = so.seeded_rational_point(problem.n, 3)
            xs = [PolyNum.var(problem.n, 1, i, point[i]) for i in range(problem.n)]
            exact = problem.function(point)
            expanded = problem.function(xs)
            self.assertEqual(len(exact), problem.m, name)
            for value, poly in zip(exact, expanded, strict=True):
                self.assertEqual(value, so.poly_eval(poly.poly, [0] * problem.n), name)

    def test_hand_derived_structure_facts(self) -> None:
        """Entries that vanish at a point are still structural (zero, but present)."""
        tri = so.TridiagonalProblem(3)
        jac = tri.jacobian([F(1, 2), F(3, 4), F(1)])
        self.assertEqual(jac[(1, 1)], F(0))
        self.assertIn((1, 1), jac)
        band = so.BandedProblem(3, 1, 1)
        self.assertEqual(band.jacobian([F(-1, 2), F(0), F(1)])[(1, 0)], F(0))
        shooting = so.MultipleShootingProblem(2, F(1, 10))
        self.assertEqual(shooting.jacobian([F(0)] * 8)[(1, 0)], F(0))
        # the shared parameter column of the sensor network is dense
        sensor = so.SensorNetworkProblem(4, [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2)])
        self.assertTrue(all(sensor.n - 1 in row for row in sensor.rows()))
        # arrowhead: a dense first row and a dense first column
        arrow = so.ArrowheadProblem(5)
        self.assertEqual(arrow.rows()[0], [0, 1, 2, 3, 4])
        self.assertTrue(all(row[0] == 0 for row in arrow.rows()))


class BratuTests(unittest.TestCase):
    """The transcendental problem in floats."""

    def test_jacobian_against_central_differences(self) -> None:
        """Analytic entries within 1e-6 of central differences (h = 1e-5).

        The truncation error is h^2/6 * lam * exp(u) ~ 1e-10 * 4 and the
        rounding error is eps * |F| / h ~ 1e-16 * 10 / 1e-5 = 1e-10, so 1e-6
        leaves four orders of margin without hiding a wrong coefficient.
        """
        problem = so.Bratu2DProblem(4, 3, 0.5)
        for seed in (1, 2, 3):
            x = [float(v) / 2 for v in so.seeded_rational_point(problem.n, seed)]
            analytic = problem.jacobian(x)
            h = 1e-5
            fd: dict[tuple[int, int], float] = {}
            for j in range(problem.n):
                up = list(x)
                dn = list(x)
                up[j] += h
                dn[j] -= h
                fu = problem.function(up, math)
                fd_col = problem.function(dn, math)
                for i in range(problem.m):
                    fd[(i, j)] = (fu[i] - fd_col[i]) / (2 * h)
            pattern = {(i, j) for i, row in enumerate(problem.rows()) for j in row}
            self.assertEqual(set(analytic), pattern)
            for key, value in fd.items():
                expected = analytic.get(key, 0.0)
                self.assertAlmostEqual(value, expected, delta=1e-6, msg=str(key))
            nonzero = {k for k, v in fd.items() if abs(v) > 1e-6}
            self.assertEqual(nonzero, pattern)

    def test_index_map_and_literal_values(self) -> None:
        """Index map k = ix + nx * iy on a 3 x 2 grid; u = 0 gives F = -lam."""
        problem = so.Bratu2DProblem(3, 2, 2.0)
        self.assertEqual(
            problem.rows(),
            [[0, 1, 3], [0, 1, 2, 4], [1, 2, 5], [0, 3, 4], [1, 3, 4, 5], [2, 4, 5]],
        )
        self.assertEqual(problem.function([0.0] * 6, math), [-2.0] * 6)
        # u = e_0: F_0 = 4 - 2 e, its east and north neighbours get -1
        out = problem.function([1.0, 0, 0, 0, 0, 0], math)
        self.assertAlmostEqual(out[0], 4 - 2 * math.e, places=14)
        self.assertEqual(out[1], -1.0 - 2.0)
        self.assertEqual(out[3], -1.0 - 2.0)
        self.assertEqual(out[2], -2.0)


class HessianProblemTests(unittest.TestCase):
    """Gradients, Hessians and patterns against exact second-order expansion."""

    def test_gradient_and_hessian_equal_expansion(self) -> None:
        """Entries equal the exact derivative coefficients; Hessian is symmetric."""
        for name, problem in HESSIAN_PROBLEMS:
            pattern = {(i, j) for i, row in enumerate(problem.rows()) for j in row}
            for seed in SEEDS:
                point = so.seeded_rational_point(problem.n, seed)
                grad, hess = expand_hessian(problem, point)
                with self.subTest(problem=name, seed=seed):
                    analytic_grad = problem.gradient(point)
                    analytic_hess = problem.hessian(point)
                    self.assertEqual(set(analytic_hess), pattern)
                    for key, value in analytic_hess.items():
                        self.assertEqual(value, hess[key], key)
                        self.assertEqual(value, analytic_hess[(key[1], key[0])], key)
                    for key, value in hess.items():
                        self.assertEqual(value, hess[(key[1], key[0])])
                        if key not in pattern:
                            self.assertEqual(value, 0, key)
                    self.assertEqual(analytic_grad, grad)

    def test_pattern_is_union_of_nonzeros(self) -> None:
        """Symmetric hand pattern: covers every nonzero and is hit by some seed."""
        for name, problem in HESSIAN_PROBLEMS:
            pattern = {(i, j) for i, row in enumerate(problem.rows()) for j in row}
            self.assertEqual(pattern, {(j, i) for i, j in pattern}, name)
            self.assertTrue(all((k, k) in pattern for k in range(problem.n)), name)
            union: set[tuple[int, int]] = set()
            for seed in SEEDS:
                point = so.seeded_rational_point(problem.n, seed)
                _, hess = expand_hessian(problem, point)
                nonzero = {k for k, v in hess.items() if v != 0}
                with self.subTest(problem=name, seed=seed):
                    self.assertLessEqual(nonzero, pattern)
                union |= nonzero
            with self.subTest(problem=name):
                self.assertEqual(union, pattern)

    def test_gradient_is_derivative_of_function(self) -> None:
        """The first-order expansion of f gives the analytic gradient (both orders)."""
        for name, problem in HESSIAN_PROBLEMS:
            point = so.seeded_rational_point(problem.n, 4)
            xs = [PolyNum.var(problem.n, 1, i, point[i]) for i in range(problem.n)]
            value = problem.function(xs)
            first = {
                i: so.raw_partial(value.poly, unit(problem.n, i))
                for i in range(problem.n)
            }
            self.assertEqual(first, problem.gradient(point), name)
            self.assertEqual(
                so.poly_eval(value.poly, [0] * problem.n), problem.function(point), name
            )

    def test_literal_values(self) -> None:
        """Hand values: Rosenbrock minimum, a worked arrow function."""
        ros = so.ChainedRosenbrock(3)
        ones = [F(1)] * 3
        self.assertEqual(ros.function(ones), F(0))
        self.assertEqual(ros.gradient(ones), {0: F(0), 1: F(0), 2: F(0)})
        # H_00 = 1200 - 400 + 2 = 802, H_11 = 802 + 200 = 1002, H_22 = 200
        h = ros.hessian(ones)
        self.assertEqual((h[(0, 0)], h[(1, 1)], h[(2, 2)]), (F(802), F(1002), F(200)))
        self.assertEqual((h[(0, 1)], h[(1, 2)]), (F(-400), F(-400)))
        self.assertNotIn((2, 0), h)
        # arrow function at (1, 2, 3): x0^2 (4 + 9) + (1 + 16 + 81) = 13 + 98
        arrow = so.ArrowFunction(3)
        self.assertEqual(arrow.function([F(1), F(2), F(3)]), F(111))
        # banded quartic, n = 3, b = 1 at (1, 2, 3): 4 + 36 + (1 + 4 + 9)
        quartic = so.BandedQuartic(3, 1)
        self.assertEqual(quartic.function([F(1), F(2), F(3)]), F(54))
        # graph cubic edge (0, 1) weight 2 at (1, 2): 2*1*2 + 1 + 8
        cubic = so.GraphCubic(2, [(0, 1)], [F(2)])
        self.assertEqual(cubic.function([F(1), F(2)]), F(13))


class ModuleIndependenceTests(unittest.TestCase):
    """The oracle imports only from the standard library."""

    def test_imports_are_standard_library_only(self) -> None:
        """Parse the module and check every imported root name."""
        path = Path(__file__).with_name("structure_oracles.py")
        tree = ast.parse(path.read_text(encoding="utf-8"))
        roots: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots |= {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom):
                self.assertEqual(node.level, 0)
                roots.add((node.module or "").split(".")[0])
        self.assertTrue(roots)
        forbidden = ("uncertis", "numpy", "scipy", "mpmath", "sympy")
        for root in roots:
            self.assertFalse(root.startswith(forbidden), root)
            self.assertIn(root, sys.stdlib_module_names, root)
        self.assertIn("fractions", roots)


if __name__ == "__main__":
    unittest.main()
