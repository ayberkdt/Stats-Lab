"""Tests for the positive-weight Gaussian cubature rules of degree five and seven.

Every expected number is a closed form recomputed in the test or an
independent route:

* the exact Gaussian moment of a monomial (a product of odd double
  factorials, Isserlis moments, classical), evaluated on the points and
  weights of the rule and not on its orbit formulas: every monomial for
  small dimensions, a seeded sample of monomials for the others;
* the ingredients of the exactness argument, checked separately: the stored
  sign codes have no even zero sum of the required size (orthogonal-array
  strength), the designs cover every triple of coordinates equally often,
  and the seven symmetric moment equations hold on the stored parameters;
* the support bound, against the library's fully symmetric fifth-degree
  rule, whose axis weight changes sign where the bound says it must;
* linear maps, whose image moments are known in closed form.

References:
    [EQ-MEAS-FUS-152], [EQ-MEAS-FUS-153], [EQ-MEAS-FUS-154],
    [EQ-MEAS-FUS-155].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    PositiveRule,
    fifth_degree_rule,
    positive_cubature_expectation,
    positive_cubature_transform,
    positive_gaussian_rule,
    positive_rule_min_support,
)
from uncertis.measurement.estimation import positive_cubature as pc


def normal_moment(exponents: Sequence[int]) -> float:
    """Return ``E prod x_i^(a_i)`` for independent standard normals.

    Args:
        exponents: The exponents ``a_i``.

    Returns:
        ``prod (a_i - 1)!!`` when every exponent is even, else zero.

    References:
        [EQ-MEAS-FUS-152]. Oracle (Isserlis moments, classical).

    """
    out = 1.0
    for a in exponents:
        if a % 2:
            return 0.0
        out *= math.prod(range(a - 1, 0, -2))
    return out


def rule_moment(rule: PositiveRule, exponents: dict[int, int]) -> float:
    """Return ``sum_i w_i prod_j x_ij^(a_j)`` on the points of a rule.

    Args:
        rule: The rule.
        exponents: Coordinate -> exponent (zero exponents omitted).

    Returns:
        The weighted sum.

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    items = list(exponents.items())
    return math.fsum(
        w * math.prod(x[j] ** a for j, a in items)
        for x, w in zip(rule.points, rule.weights, strict=True)
    )


def monomials(dimension: int, degree: int) -> list[dict[int, int]]:
    """List every monomial of total degree at most ``degree``.

    Args:
        dimension: Number of coordinates.
        degree: Largest total degree.

    Returns:
        Exponent maps, one per monomial.

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    out = []
    for k in range(degree + 1):
        for combo in itertools.combinations_with_replacement(range(dimension), k):
            e: dict[int, int] = {}
            for j in combo:
                e[j] = e.get(j, 0) + 1
            out.append(e)
    return out


def sampled_monomials(
    dimension: int, degree: int, count: int, seed: int
) -> list[dict[int, int]]:
    """Draw monomials of every total degree up to ``degree``, even ones favoured.

    Args:
        dimension: Number of coordinates.
        degree: Largest total degree.
        count: Number of monomials.
        seed: Seed of :class:`random.Random`.

    Returns:
        Exponent maps.

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    rnd = random.Random(seed)
    out = []
    for i in range(count):
        k = rnd.randint(1, degree)
        if i % 2 == 0:  # every exponent even: the non-trivial moments
            half = rnd.randint(1, degree // 2)
            coords = [rnd.randrange(dimension) for _ in range(half)]
            e: dict[int, int] = {}
            for j in coords:
                e[j] = e.get(j, 0) + 2
        else:
            e = {}
            for _ in range(k):
                j = rnd.randrange(dimension)
                e[j] = e.get(j, 0) + 1
        out.append(e)
    return out


def worst_error(rule: PositiveRule, monos: Sequence[dict[int, int]]) -> float:
    """Return the largest error of the rule on monomials (relative above one).

    Args:
        rule: The rule.
        monos: Exponent maps.

    Returns:
        ``max |Q(x^a) - E x^a| / max(1, |E x^a|)``.

    References:
        [EQ-MEAS-FUS-152]. No mathematical equation is evaluated.

    """
    worst = 0.0
    for e in monos:
        exact = normal_moment(list(e.values()))
        worst = max(worst, abs(rule_moment(rule, e) - exact) / max(1.0, abs(exact)))
    return worst


class TestRules(unittest.TestCase):
    """Exactness, positivity and the counts of the rules."""

    def test_all_monomials_small_dimensions(self) -> None:
        """Every monomial up to the degree is exact for ``n = 1 .. 6``."""
        for degree in (3, 5, 7):
            for n in range(1, 7):
                rule = positive_gaussian_rule(n, degree)
                self.assertLess(
                    worst_error(rule, monomials(n, degree)), 1e-12, (n, degree)
                )

    def test_sampled_monomials_large_dimensions(self) -> None:
        """Seeded monomials are exact for the dimensions of the benchmark."""
        for degree, dims, count in ((5, (9, 12, 20, 31), 300), (7, (9, 12, 20), 80)):
            for n in dims:
                rule = positive_gaussian_rule(n, degree)
                monos = sampled_monomials(n, degree, count, seed=n + degree)
                self.assertLess(worst_error(rule, monos), 1e-12, (n, degree))

    def test_degree_is_exact(self) -> None:
        """``x_1^(degree + 1)`` is not integrated exactly."""
        for degree in (5, 7):
            for n in (3, 6, 12):
                rule = positive_gaussian_rule(n, degree)
                e = {0: degree + 1}
                exact = normal_moment([degree + 1])
                self.assertGreater(abs(rule_moment(rule, e) - exact) / exact, 1e-3)

    def test_weights_positive_and_normalized(self) -> None:
        """Every weight is positive and they sum to one."""
        for degree, top in ((5, 31), (7, 20)):
            for n in range(1, top + 1):
                rule = positive_gaussian_rule(n, degree)
                self.assertGreater(min(rule.weights), 0.0, (n, degree))
                self.assertAlmostEqual(math.fsum(rule.weights), 1.0, delta=1e-13)
                self.assertEqual(len(set(rule.points)), len(rule.points))

    def test_point_counts_degree_five(self) -> None:
        """The counts follow ``2^(r + 1) + 2 n`` (Stroud's for n <= 5)."""
        expected = {
            3: 14,
            4: 24,
            5: 42,
            6: 44,
            7: 78,
            8: 144,
            9: 146,
            12: 280,
            20: 1064,
        }
        for n, count in expected.items():
            self.assertEqual(len(positive_gaussian_rule(n, 5).points), count, n)

    def test_point_counts_degree_seven(self) -> None:
        """The stored and projected degree-seven rules have the recorded counts."""
        expected = {
            3: 27,
            6: 137,
            8: 352,
            9: 915,
            10: 1013,
            11: 2323,
            12: 2697,
            13: 5605,
            16: 6368,
            17: 11490,
            20: 12752,
        }
        for n, count in expected.items():
            self.assertEqual(len(positive_gaussian_rule(n, 7).points), count, n)

    def test_radius_cap_degree_seven(self) -> None:
        """Every node of the stored degree-seven rules lies within radius 6."""
        for n in range(3, 21):
            self.assertLessEqual(positive_gaussian_rule(n, 7).max_radius, 6.0 + 1e-9)

    def test_invalid_arguments(self) -> None:
        """Degree nine, too large dimensions and non-integers are refused."""
        for args in ((6, 9), (21, 7), (32, 5), (0, 5), (2.0, 5), (True, 5), (6, True)):
            with self.assertRaises(ValueError):
                positive_gaussian_rule(*args)


class TestIngredients(unittest.TestCase):
    """The parts of the exactness argument, one by one."""

    def test_sign_codes_have_the_strength(self) -> None:
        """No even number of columns up to the strength sums to zero."""
        for n, (r, cols) in pc._SIGNS5.items():
            self.assertEqual(len(cols), n)
            self.assertTrue(all(0 <= v < 2**r for v in cols))
            self.assertTrue(pc._no_even_zero_sum(cols, 4), n)
        for n, (code, _, _) in pc._RULE7.items():
            if code is not None:
                self.assertEqual(len(code[1]), n)
                self.assertTrue(pc._no_even_zero_sum(code[1], 6), n)

    def test_sign_rows_are_balanced(self) -> None:
        """Every character ``chi_T`` with ``1 <= |T| <= 5`` averages to zero (n = 9)."""
        rows = pc._code_rows(9, pc._SIGNS5[9])
        for size in range(1, 6):
            for t in itertools.combinations(range(9), size):
                total = sum(math.prod(s[j] for j in t) for s in rows)
                self.assertEqual(total, 0.0, t)

    def test_designs_cover_triples_equally(self) -> None:
        """Hadamard and Steiner designs are 3-designs."""
        cases = [("hadamard", 8), ("hadamard", 12), ("hadamard", 20)]
        cases += [("sqs", 8), ("sqs", 10), ("sqs", 16), ("sqs", 20)]
        for name, n in cases:
            blocks = pc._design(name, n)
            cover: dict[tuple[int, ...], int] = {}
            for b in blocks:
                for t in itertools.combinations(sorted(b), 3):
                    cover[t] = cover.get(t, 0) + 1
            values = {cover.get(t, 0) for t in itertools.combinations(range(n), 3)}
            self.assertEqual(len(values), 1, (name, n))
            self.assertNotIn(0, values)

    def test_symmetric_equations_hold(self) -> None:
        """The seven moment equations hold on every stored degree-seven rule."""
        for n in pc._RULE7:
            self.assertLess(positive_gaussian_rule(n, 7).residual, 1e-13, n)

    def test_projected_dimensions(self) -> None:
        """A dimension without a stored rule uses a projection, still exact."""
        missing = [n for n in range(3, 21) if n not in pc._RULE7]
        self.assertEqual(sorted(missing), sorted(pc._PROJECT7))
        for n in missing:
            rule = positive_gaussian_rule(n, 7)
            self.assertIn("projection", rule.construction)
            monos = sampled_monomials(n, 7, 40, seed=100 + n)
            self.assertLess(worst_error(rule, monos), 1e-12, n)


class TestSupportBound(unittest.TestCase):
    """The support bound and the sign change it predicts."""

    def test_values(self) -> None:
        """``(n + 2) / 3`` at degree four or five, the cube root form at nine."""
        self.assertEqual(positive_rule_min_support(4, 5), 2)
        self.assertEqual(positive_rule_min_support(5, 5), 3)
        self.assertEqual(positive_rule_min_support(20, 5), 8)
        # degree seven: s^2 >= (n + 2)(n + 4) / 15
        self.assertEqual(positive_rule_min_support(8, 7), 3)
        self.assertEqual(positive_rule_min_support(9, 7), 4)
        self.assertEqual(positive_rule_min_support(20, 7), 6)
        # degree nine: s^3 >= (n + 2)(n + 4)(n + 6) / 105
        self.assertEqual(positive_rule_min_support(12, 9), 4)
        self.assertEqual(positive_rule_min_support(3, 3), 1)
        with self.assertRaises(ValueError):
            positive_rule_min_support(0, 5)
        with self.assertRaises(ValueError):
            positive_rule_min_support(4, 1)

    def test_predicts_the_sign_of_the_fifth_degree_rule(self) -> None:
        """The ``2 n^2 + 1`` rule (support two) is positive iff ``n <= 4``."""
        for n in range(2, 12):
            rule = fifth_degree_rule(n)
            support = max(sum(1 for c in x if c != 0.0) for x in rule.points)
            self.assertEqual(support, 2)
            forced = positive_rule_min_support(n, 5) > support
            self.assertEqual(min(rule.weights) < 0.0, forced, n)

    def test_positive_rules_respect_it(self) -> None:
        """The positive rules have a node at least as dense as the bound."""
        for degree, dims in ((5, (6, 12, 20, 31)), (7, (6, 9, 12, 20))):
            for n in dims:
                rule = positive_gaussian_rule(n, degree)
                support = max(sum(1 for c in x if c != 0.0) for x in rule.points)
                self.assertGreaterEqual(support, positive_rule_min_support(n, degree))


class TestPropagation(unittest.TestCase):
    """Expectation and transform with a mean and a covariance."""

    MEAN = (0.3, -0.2, 0.1, 0.25, -0.4, 0.05)
    COV = tuple(
        tuple((0.5 if i == j else 0.1 / (1 + abs(i - j))) for j in range(6))
        for i in range(6)
    )

    def test_linear_map(self) -> None:
        """A linear map gives ``A m``, ``A P A'`` and ``P A'``."""
        a = ((1.0, 2.0, 0.0, -1.0, 0.5, 0.0), (0.0, 1.0, 1.0, 0.0, 0.0, 3.0))

        def f(x: Sequence[float]) -> tuple[float, ...]:
            return tuple(math.fsum(r[j] * x[j] for j in range(6)) for r in a)

        for degree in (3, 5, 7):
            out = positive_cubature_transform(f, self.MEAN, self.COV, degree)
            for i in range(2):
                am = math.fsum(a[i][j] * self.MEAN[j] for j in range(6))
                self.assertAlmostEqual(out.mean[i], am, delta=1e-12)
                for k in range(2):
                    apa = math.fsum(
                        a[i][j] * self.COV[j][m] * a[k][m]
                        for j in range(6)
                        for m in range(6)
                    )
                    self.assertAlmostEqual(out.covariance[i][k], apa, delta=1e-12)
                for j in range(6):
                    pa = math.fsum(self.COV[j][m] * a[i][m] for m in range(6))
                    self.assertAlmostEqual(out.cross_covariance[j][i], pa, delta=1e-12)

    def test_quadratic_expectation(self) -> None:
        """``E x_1^2 x_2^2`` from the mean and the covariance (Isserlis)."""
        m, p = self.MEAN, self.COV
        exact = (
            p[0][0] * p[1][1]
            + 2 * p[0][1] ** 2
            + m[0] ** 2 * p[1][1]
            + m[1] ** 2 * p[0][0]
            + 4 * m[0] * m[1] * p[0][1]
            + m[0] ** 2 * m[1] ** 2
        )
        for degree in (5, 7):
            got = positive_cubature_expectation(
                lambda x: (x[0] ** 2 * x[1] ** 2,), m, p, degree
            )
            self.assertAlmostEqual(got[0], exact, delta=1e-12)

    def test_nonnegative_map_and_psd_covariance(self) -> None:
        """A bump has a positive estimate; a nonlinear map a PSD covariance."""
        for degree in (5, 7):
            bump = positive_cubature_expectation(
                lambda x: (math.exp(-4.0 * math.fsum(c * c for c in x)),),
                (0.0,) * 6,
                tuple(
                    tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6)
                ),
                degree,
            )
            self.assertGreater(bump[0], 0.0)
            out = positive_cubature_transform(
                lambda x: (math.sin(x[0] + x[1]), x[2] ** 2 - x[3], math.cos(3 * x[4])),
                self.MEAN,
                self.COV,
                degree,
            )
            c = out.covariance
            # 3x3 leading principal minors are non-negative for a PSD matrix
            self.assertGreaterEqual(c[0][0], 0.0)
            self.assertGreaterEqual(c[0][0] * c[1][1] - c[0][1] * c[1][0], -1e-15)
            det = (
                c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1])
                - c[0][1] * (c[1][0] * c[2][2] - c[1][2] * c[2][0])
                + c[0][2] * (c[1][0] * c[2][1] - c[1][1] * c[2][0])
            )
            self.assertGreaterEqual(det, -1e-15)
            self.assertEqual(out.points, len(positive_gaussian_rule(6, degree).points))


if __name__ == "__main__":
    unittest.main()
