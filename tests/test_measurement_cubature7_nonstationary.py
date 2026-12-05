"""Tests for the degree-seven cubature rule and the non-stationary correlations.

Work package 11 of the measurement roadmap has no stored fixture for these
additions, so no test name carries an ``FX-`` identifier (the oracle names
start with ``wp11l``). Every expected number is a closed form recomputed in
the test or an independent route:

* the exact Gaussian moment of every monomial (a product of double factorials
  written from ``math.factorial``) for the exhaustive exactness test, the
  closed forms of ``E u^6`` and ``E u^4 v^2`` for jointly normal ``u`` and
  ``v`` (Isserlis' theorem, classical, written out in the test) for a
  non-diagonal covariance and a non-zero mean, dense tensor Gauss-Hermite
  quadrature of sixteen nodes per dimension, and seeded Monte Carlo within a few
  Monte Carlo standard errors;
* the stationary squared-exponential matrix of
  :class:`uncertis.stats.processes.CovarianceKernel`, a Hadamard product of
  one-dimensional Gibbs matrices, a hand-evaluated Gibbs value and a
  trapezoidal integral of the product of two normal densities for the Gibbs
  correlation, a closed-form periodic kernel and ``x -> x^3`` warp for the
  warped correlation, and an information-form inverse, sequential scalar
  updates and seeded coverage for the field posterior.

References:
    [EQ-MEAS-FUS-090], [EQ-MEAS-FUS-091], [EQ-MEAS-FUS-092],
    [EQ-MEAS-FUS-093], [EQ-MEAS-FUS-094].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Callable, Sequence

from uncertis.measurement import (
    cubature5_expectation,
    cubature7_expectation,
    cubature7_transform,
    exponential_correlation,
    gaussian_field_posterior,
    gibbs_correlation,
    gibbs_covariance,
    seventh_degree_rule,
    squared_exponential_correlation,
    warped_correlation,
    warped_covariance,
)
from uncertis.numerics.linalg import cholesky, symmetric_eigen
from uncertis.stats.processes import CovarianceKernel
from uncertis.uq.bayesian.correlated import gauss_hermite_rule

REL = 1e-12


def double_factorial_odd(k: int) -> int:
    """Return ``(2 k - 1)!! = (2 k)! / (2^k k!)``.

    Args:
        k: Non-negative integer.

    Returns:
        The product of the odd numbers up to ``2 k - 1``.

    References:
        [EQ-MEAS-FUS-090]. Oracle for the standard normal moments.

    """
    return math.factorial(2 * k) // (2**k * math.factorial(k))


def normal_monomial_moment(exponents: Sequence[int]) -> float:
    """Return ``E prod xi_i^{a_i}`` for independent standard normals.

    Args:
        exponents: The exponents ``a_i``.

    Returns:
        Zero when an exponent is odd, else ``prod (a_i - 1)!!``.

    References:
        [EQ-MEAS-FUS-090]. Oracle for the exactness test.

    """
    if any(a % 2 for a in exponents):
        return 0.0
    return float(math.prod(double_factorial_odd(a // 2) for a in exponents))


def rule_monomial(n: int, exponents: Sequence[int]) -> float:
    """Return the rule's value of one monomial.

    Args:
        n: Dimension.
        exponents: The exponents.

    Returns:
        ``sum_i w_i prod_j x_ij^{a_j}``.

    References:
        [EQ-MEAS-FUS-090].

    """
    rule = seventh_degree_rule(n)
    return math.fsum(
        w * math.prod(x**a for x, a in zip(p, exponents, strict=True))
        for p, w in zip(rule.points, rule.weights, strict=True)
    )


def exponent_tuples(n: int, degree: int) -> list[tuple[int, ...]]:
    """Return every exponent tuple of total degree ``degree``.

    Args:
        n: Number of variables.
        degree: Total degree.

    Returns:
        The tuples, ``C(n + degree - 1, degree)`` of them.

    References:
        [EQ-MEAS-FUS-090]. No mathematical equation is evaluated.

    """
    if n == 1:
        return [(degree,)]
    return [
        (a, *rest)
        for a in range(degree + 1)
        for rest in exponent_tuples(n - 1, degree - a)
    ]


def tensor_gauss_hermite(
    g: Callable[[list[float]], list[float]],
    mean: Sequence[float],
    chol: Sequence[Sequence[float]],
    order: int = 16,
) -> list[float]:
    """Return ``E g(x)`` for ``x ~ N(mean, L L')`` by dense tensor quadrature.

    Args:
        g: Vector-valued function.
        mean: Mean.
        chol: Lower Cholesky factor ``L``.
        order: Nodes per dimension.

    Returns:
        The tensor Gauss-Hermite estimate with ``order^n`` nodes.

    References:
        [EQ-MEAS-GUM-074] for the one-dimensional rule.

    """
    nodes, weights = gauss_hermite_rule(order)
    n = len(mean)
    total: list[float] | None = None
    for idx in itertools.product(range(order), repeat=n):
        wt = math.prod(weights[i] for i in idx)
        z = [nodes[i] for i in idx]
        x = [mean[a] + sum(chol[a][b] * z[b] for b in range(n)) for a in range(n)]
        vals = g(x)
        if total is None:
            total = [wt * v for v in vals]
        else:
            total = [t + wt * v for t, v in zip(total, vals, strict=True)]
    assert total is not None
    return total


class Wp11lDegreeSevenRule(unittest.TestCase):
    """Exactness, structure and use of the degree-seven rule."""

    def test_wp11l_every_monomial_up_to_degree_seven_n1_to_6(self) -> None:
        """All monomials of degree <= 7 equal the Gaussian moment (n = 1..6)."""
        counts = []
        for n in range(1, 7):
            count = 0
            for degree in range(8):
                for ex in exponent_tuples(n, degree):
                    exact = normal_monomial_moment(ex)
                    got = rule_monomial(n, ex)
                    self.assertLessEqual(
                        abs(got - exact), REL * max(1.0, abs(exact)), (n, ex)
                    )
                    count += 1
            counts.append(count)
        self.assertEqual(
            counts,
            [math.comb(n + 7, 7) for n in range(1, 7)],
        )
        self.assertEqual(counts, [8, 36, 120, 330, 792, 1716])

    def test_wp11l_not_exact_at_degree_eight(self) -> None:
        """Some monomial of degree 8 is wrong by a large margin (n = 1..6)."""
        errors = []
        for n in range(1, 7):
            worst = max(
                abs(rule_monomial(n, ex) - normal_monomial_moment(ex))
                for ex in exponent_tuples(n, 8)
            )
            errors.append(worst)
            self.assertGreater(worst, 1.0, n)
        # x1^8 in one dimension: the four-point rule gives 81, not 105
        self.assertAlmostEqual(rule_monomial(1, (8,)), 81.0, delta=1e-12)
        self.assertAlmostEqual(errors[0], 24.0, delta=1e-12)

    def test_wp11l_odd_monomials_of_degree_nine_and_eleven_vanish(self) -> None:
        """Odd monomials of degree 9 and 11 vanish by the symmetry of the rule."""
        for n in (2, 3, 4):
            for ex in exponent_tuples(n, 9) + exponent_tuples(n, 11):
                if any(a % 2 for a in ex):
                    self.assertAlmostEqual(rule_monomial(n, ex), 0.0, delta=1e-9)

    def test_wp11l_one_dimension_is_gauss_hermite(self) -> None:
        """The rule for n = 1 equals the four-point Gauss-Hermite rule."""
        rule = seventh_degree_rule(1)
        pairs = sorted(zip((p[0] for p in rule.points), rule.weights, strict=True))
        nodes, weights = gauss_hermite_rule(4)
        for (x, w), gx, gw in zip(pairs, nodes, weights, strict=True):
            self.assertLessEqual(abs(x - gx), REL * max(1.0, abs(gx)))
            self.assertLessEqual(abs(w - gw), REL * gw)
        # closed form of the nodes: x^2 = 3 -+ sqrt 6
        expected = sorted(
            s * math.sqrt(3.0 + t * math.sqrt(6.0))
            for s in (1.0, -1.0)
            for t in (1.0, -1.0)
        )
        for (x, _), e in zip(pairs, expected, strict=True):
            self.assertLessEqual(abs(x - e), REL * abs(e))

    def test_wp11l_structure_counts_signs_and_radii(self) -> None:
        """Point counts, weight sums, signs and the pair and triple radii."""
        sizes = [len(seventh_degree_rule(n).points) for n in range(1, 7)]
        self.assertEqual(sizes, [4, 12, 32, 72, 100, 244])
        for n in range(1, 7):
            rule = seventh_degree_rule(n)
            self.assertLessEqual(abs(math.fsum(rule.weights) - 1.0), 1e-15)
            self.assertEqual(len(rule.points), len(rule.weights))
            negative = [w for w in rule.weights if w < 0.0]
            self.assertEqual(bool(negative), n >= 6, n)
            for p in rule.points:
                self.assertEqual(len(p), n)
            # the pair orbit has radius^2 (n + 4) / 2 and weight 2 (5 - n) / (n + 4)^3
            if 2 <= n <= 4 or n == 6:
                pair = [
                    (p, w)
                    for p, w in zip(rule.points, rule.weights, strict=True)
                    if sum(1 for v in p if v != 0.0) == 2
                ]
                self.assertEqual(len(pair), 2 * n * (n - 1))
                for p, w in pair:
                    self.assertLessEqual(
                        abs(
                            p[0] ** 2 + p[1] ** 2 + sum(v * v for v in p[2:]) - (n + 4)
                        ),
                        1e-12 * (n + 4),
                    )
                    self.assertLessEqual(
                        abs(w - 2.0 * (5 - n) / (n + 4) ** 3),
                        1e-14,
                    )
            if n >= 3:
                triple = [
                    (p, w)
                    for p, w in zip(rule.points, rule.weights, strict=True)
                    if sum(1 for v in p if v != 0.0) == 3
                ]
                self.assertEqual(len(triple), 4 * n * (n - 1) * (n - 2) // 3)
                for p, w in triple:
                    self.assertLessEqual(
                        abs(sum(v * v for v in p) - (n + 4)), 1e-12 * (n + 4)
                    )
                    self.assertLessEqual(abs(w - 27.0 / (8.0 * (n + 4) ** 3)), 1e-15)
        # the pair orbit has weight zero at n = 5 and is omitted
        five = seventh_degree_rule(5)
        self.assertFalse(any(sum(1 for v in p if v != 0.0) == 2 for p in five.points))

    def test_wp11l_moment_equations_hold_in_higher_dimensions(self) -> None:
        """The seven even monomial classes hold for n = 7..12 (real nodes)."""
        classes = [
            (0,),
            (2,),
            (4,),
            (2, 2),
            (6,),
            (4, 2),
            (2, 2, 2),
        ]
        for n in range(7, 13):
            for cls in classes:
                ex = (*cls, *(0,) * (n - len(cls)))
                exact = normal_monomial_moment(ex)
                got = rule_monomial(n, ex)
                self.assertLessEqual(
                    abs(got - exact), 1e-11 * max(1.0, exact), (n, cls)
                )
        # an odd monomial and a mixed degree-seven one
        self.assertAlmostEqual(rule_monomial(9, (3, 3, 1) + (0,) * 6), 0.0, delta=1e-12)

    def test_wp11l_degree_seven_polynomials_with_mean_and_covariance(self) -> None:
        """E u^6 and E u^4 v^2 (jointly normal, shifted) match Isserlis closed forms."""
        mean = [0.4, -0.7, 0.2]
        cov = [[1.2, 0.3, -0.2], [0.3, 0.9, 0.25], [-0.2, 0.25, 0.7]]
        a = [0.8, -0.5, 0.3]
        b = [-0.2, 0.6, 0.9]

        def dot(u: Sequence[float], x: Sequence[float]) -> float:
            """Return ``u . x``.

            References:
                [EQ-MEAS-FUS-091]. No mathematical equation is evaluated.

            """
            return sum(p * q for p, q in zip(u, x, strict=True))

        def quad(u: Sequence[float], v: Sequence[float]) -> float:
            """Return ``u' P v``.

            References:
                [EQ-MEAS-FUS-091]. No mathematical equation is evaluated.

            """
            return sum(u[i] * cov[i][j] * v[j] for i in range(3) for j in range(3))

        mu_u, mu_v = dot(a, mean), dot(b, mean)
        s_uu, s_vv, s_uv = quad(a, a), quad(b, b), quad(a, b)

        def g(x: Sequence[float]) -> list[float]:
            """Return ``(u^6, u^4 v^2, u^3 v^3 + u)``.

            References:
                [EQ-MEAS-FUS-091]. No mathematical equation is evaluated.

            """
            u, v = dot(a, x), dot(b, x)
            return [u**6, u**4 * v**2, u**3 * v**3 + u]

        got = cubature7_expectation(g, mean, cov)
        # E u^6 for u ~ N(mu, s^2): mu^6 + 15 mu^4 s^2 + 45 mu^2 s^4 + 15 s^6
        e1 = mu_u**6 + 15 * mu_u**4 * s_uu + 45 * mu_u**2 * s_uu**2 + 15 * s_uu**3
        self.assertLessEqual(abs(got[0] - e1), REL * abs(e1))

        # E u^4 v^2 by expanding u = mu_u + p, v = mu_v + q (p, q centred normal)
        # with central moments from Isserlis: E p^i q^j for i + j <= 6
        def central(i: int, j: int) -> float:
            """Return ``E p^i q^j`` for centred jointly normal ``p, q``.

            References:
                Isserlis' theorem, classical, not read; counted pairings.

            """
            if (i + j) % 2:
                return 0.0
            # count pairings: choose c cross pairs, the rest paired within
            total = 0.0
            for c in range(min(i, j) + 1):
                if (i - c) % 2 or (j - c) % 2:
                    continue
                ways = (
                    math.comb(i, c)
                    * math.comb(j, c)
                    * math.factorial(c)
                    * double_factorial_odd((i - c) // 2)
                    * double_factorial_odd((j - c) // 2)
                )
                total += (
                    ways * s_uv**c * s_uu ** ((i - c) // 2) * s_vv ** ((j - c) // 2)
                )
            return total

        def shifted(pu: int, pv: int, mu_a: float, mu_b: float) -> float:
            """Return ``E (mu_a + p)^pu (mu_b + q)^pv``.

            References:
                Binomial expansion with the central moments above.

            """
            return math.fsum(
                math.comb(pu, i)
                * math.comb(pv, j)
                * mu_a ** (pu - i)
                * mu_b ** (pv - j)
                * central(i, j)
                for i in range(pu + 1)
                for j in range(pv + 1)
            )

        e2 = shifted(4, 2, mu_u, mu_v)
        self.assertLessEqual(abs(got[1] - e2), REL * abs(e2))
        e3 = shifted(3, 3, mu_u, mu_v) + mu_u
        self.assertLessEqual(abs(got[2] - e3), REL * max(1.0, abs(e3)))
        # the closed form of E u^4 v^2 with zero means (3, 12 pairing counts)
        self.assertAlmostEqual(central(4, 2), 3 * s_uu**2 * s_vv + 12 * s_uu * s_uv**2)

    def test_wp11l_linear_map_moments(self) -> None:
        """A linear map gives A m, A P A' and P A' to 1e-12."""
        mean = [0.3, -1.1, 0.5, 0.2]
        root = [
            [1.0, 0.0, 0.0, 0.0],
            [0.4, 0.9, 0.0, 0.0],
            [-0.3, 0.2, 0.8, 0.0],
            [0.1, -0.5, 0.25, 0.7],
        ]
        cov = [
            [sum(root[i][k] * root[j][k] for k in range(4)) for j in range(4)]
            for i in range(4)
        ]
        amat = [[1.0, 2.0, -1.0, 0.5], [0.0, 1.0, 3.0, -2.0]]

        def lin(x: Sequence[float]) -> list[float]:
            """Return ``A x``.

            References:
                [EQ-MEAS-FUS-091]. No mathematical equation is evaluated.

            """
            return [sum(r[j] * x[j] for j in range(4)) for r in amat]

        res = cubature7_transform(lin, mean, cov)
        mu = lin(mean)
        for got, want in zip(res.mean, mu, strict=True):
            self.assertLessEqual(abs(got - want), REL * max(1.0, abs(want)))
        for i in range(2):
            for j in range(2):
                want = sum(
                    amat[i][p] * cov[p][q] * amat[j][q]
                    for p in range(4)
                    for q in range(4)
                )
                self.assertLessEqual(abs(res.covariance[i][j] - want), REL * abs(want))
        for p in range(4):
            for j in range(2):
                want = sum(cov[p][q] * amat[j][q] for q in range(4))
                self.assertLessEqual(
                    abs(res.cross_covariance[p][j] - want), REL * max(1.0, abs(want))
                )

    def test_wp11l_nonlinear_propagation_against_tensor_gauss_hermite(self) -> None:
        """Nonlinear means match 16-node tensor quadrature, better than degree 5."""
        cov = [[1.0, 0.3, 0.2], [0.3, 0.8, -0.1], [0.2, -0.1, 0.5]]
        mean = [0.2, -0.1, 0.3]
        chol = cholesky(tuple(tuple(r) for r in cov))

        def g(x: Sequence[float]) -> list[float]:
            """Return a smooth nonlinear image.

            References:
                [EQ-MEAS-FUS-091]. Test function.

            """
            return [
                math.exp(0.5 * x[0] + 0.3 * x[1]),
                math.sin(x[0]) * x[2] + x[1] ** 2,
                1.0 / (1.0 + x[2] ** 2),
            ]

        ref = tensor_gauss_hermite(lambda x: g(x), mean, chol)
        got7 = cubature7_expectation(g, mean, cov)
        got5 = cubature5_expectation(g, mean, cov)
        err7 = [abs(a - b) for a, b in zip(got7, ref, strict=True)]
        err5 = [abs(a - b) for a, b in zip(got5, ref, strict=True)]
        for e7, e5 in zip(err7, err5, strict=True):
            self.assertLess(e7, 1e-3)
            self.assertLess(e7, e5)

    def test_wp11l_covariance_of_a_cubic_map_is_exact(self) -> None:
        """For a degree-3 map the covariance and cross-covariance are exact."""
        cov = [[1.0, 0.3, 0.2], [0.3, 0.8, -0.1], [0.2, -0.1, 0.5]]
        mean = [0.2, -0.1, 0.3]
        chol = cholesky(tuple(tuple(r) for r in cov))

        def g(x: Sequence[float]) -> list[float]:
            """Return a polynomial map of degree three.

            References:
                [EQ-MEAS-FUS-091]. Test function.

            """
            return [
                x[0] ** 2 * x[1] + x[2],
                x[1] * x[2] ** 2 - 0.5 * x[0],
                x[0] * x[1] * x[2] + x[0] ** 3,
            ]

        ref_mean = tensor_gauss_hermite(g, mean, chol)
        full = cubature7_transform(g, mean, cov)
        for a, b in zip(full.mean, ref_mean, strict=True):
            self.assertLessEqual(abs(a - b), REL * max(1.0, abs(b)))
        second = tensor_gauss_hermite(
            lambda x: [
                (g(x)[i] - ref_mean[i]) * (g(x)[j] - ref_mean[j])
                for i in range(3)
                for j in range(3)
            ],
            mean,
            chol,
        )
        cross = tensor_gauss_hermite(
            lambda x: [
                (x[i] - mean[i]) * (g(x)[j] - ref_mean[j])
                for i in range(3)
                for j in range(3)
            ],
            mean,
            chol,
        )
        for i in range(3):
            for j in range(3):
                want = second[3 * i + j]
                self.assertLessEqual(
                    abs(full.covariance[i][j] - want), 1e-11 * max(1.0, abs(want))
                )
                want = cross[3 * i + j]
                self.assertLessEqual(
                    abs(full.cross_covariance[i][j] - want),
                    1e-11 * max(1.0, abs(want)),
                )
        # the fifth-degree rule is not exact for the covariance of this map
        rule5_cov = cubature5_expectation(
            lambda x: [
                (g(x)[i] - ref_mean[i]) * (g(x)[j] - ref_mean[j])
                for i in range(3)
                for j in range(3)
            ],
            mean,
            cov,
        )
        self.assertGreater(
            max(abs(a - b) for a, b in zip(rule5_cov, second, strict=True)), 1e-3
        )

    def test_wp11l_nonlinear_propagation_against_seeded_monte_carlo(self) -> None:
        """A scalar nonlinear mean lies within 4 Monte Carlo errors of the rule."""
        cov = [[1.0, 0.3, 0.2], [0.3, 0.8, -0.1], [0.2, -0.1, 0.5]]
        mean = [0.2, -0.1, 0.3]
        chol = cholesky(tuple(tuple(r) for r in cov))

        def g(x: Sequence[float]) -> float:
            """Return a smooth scalar nonlinear function.

            References:
                [EQ-MEAS-FUS-091]. Test function.

            """
            return math.sin(x[0]) * x[2] + x[1] ** 2 * math.exp(0.3 * x[0])

        got = cubature7_expectation(lambda x: [g(x)], mean, cov)[0]
        rng = random.Random(20261203)
        draws = 150_000
        total = 0.0
        total_sq = 0.0
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(3)]
            x = [mean[a] + sum(chol[a][b] * z[b] for b in range(3)) for a in range(3)]
            v = g(x)
            total += v
            total_sq += v * v
        mc = total / draws
        mcse = math.sqrt((total_sq / draws - mc * mc) / draws)
        self.assertLess(abs(got - mc), 4.0 * mcse)
        # and the rule agrees with the quadrature much better than with the sample
        ref = tensor_gauss_hermite(lambda x: [g(x)], mean, chol)[0]
        self.assertLess(abs(got - ref), 1e-3)
        self.assertLess(abs(got - ref), mcse)

    def test_wp11l_rule_validation(self) -> None:
        """Bad dimensions, shapes and covariances are refused."""
        with self.assertRaises(ValueError):
            seventh_degree_rule(0)
        with self.assertRaises(ValueError):
            seventh_degree_rule(True)
        with self.assertRaises(ValueError):
            cubature7_expectation(lambda x: [x[0]], [0.0, 0.0], [[1.0]])
        with self.assertRaises(ValueError):
            cubature7_expectation(
                lambda x: [x[0]], [0.0, 0.0], [[1.0, 2.0], [2.0, 1.0]]
            )
        with self.assertRaises(ValueError):
            cubature7_expectation(lambda x: [float("nan")], [0.0], [[1.0]])
        with self.assertRaises(ValueError):
            cubature7_transform(
                lambda x: [x[0]] if x[0] > 0 else [x[0], x[0]], [0.0], [[1.0]]
            )


def random_points(
    rng: random.Random, count: int, dim: int, span: float, separation: float
) -> list[tuple[float, ...]]:
    """Return random points at least ``separation`` apart.

    Args:
        rng: Seeded generator.
        count: Number of points.
        dim: Dimension.
        span: Side of the cube.
        separation: Minimum Euclidean distance.

    Returns:
        The points.

    References:
        [EQ-MEAS-FUS-092]. Test layout.

    """
    pts: list[tuple[float, ...]] = []
    for _ in range(100_000):
        if len(pts) == count:
            return pts
        cand = tuple(rng.uniform(0.0, span) for _ in range(dim))
        if all(math.dist(cand, p) >= separation for p in pts):
            pts.append(cand)
    raise AssertionError("the layout does not fit in the cube")


def smooth_length(x: Sequence[float]) -> float:
    """Return a positive length scale that varies with the position.

    Args:
        x: Position.

    Returns:
        ``0.25 + 0.35 |sin(x_0)|``.

    References:
        [EQ-MEAS-FUS-092]. Test length function.

    """
    return 0.25 + 0.35 * abs(math.sin(x[0]))


def max_abs_diff(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> float:
    """Return the largest absolute entry difference of two matrices.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        ``max |a_ij - b_ij|``.

    References:
        [EQ-MEAS-FUS-092]. No mathematical equation is evaluated.

    """
    return max(
        abs(x - y)
        for ra, rb in zip(a, b, strict=True)
        for x, y in zip(ra, rb, strict=True)
    )


class Wp11lGibbsCorrelation(unittest.TestCase):
    """The squared-exponential correlation with an input-dependent length."""

    def test_wp11l_constant_length_equals_stationary_builders(self) -> None:
        """A constant length gives the stationary matrices to 1e-12."""
        rng = random.Random(11)
        for dim in (1, 2, 3):
            pts = random_points(rng, 9, dim, 3.0, 0.2)
            for ell in (0.3, 0.8, 2.5):
                gibbs = gibbs_correlation(pts, lambda x, e=ell: e)
                mine = squared_exponential_correlation(pts, ell)
                kernel = CovarianceKernel("squared_exponential", 1.0, ell)
                theirs = tuple(tuple(kernel(p, q) for q in pts) for p in pts)
                self.assertLess(max_abs_diff(gibbs, mine), REL)
                self.assertLess(max_abs_diff(gibbs, theirs), REL)
                # the same with one constant length per coordinate (anisotropic)
        pts = random_points(rng, 8, 3, 3.0, 0.2)
        ells = (0.4, 0.9, 1.7)
        aniso = gibbs_correlation(pts, lambda x: ells)
        for i, p in enumerate(pts):
            for k, q in enumerate(pts):
                want = math.exp(
                    -sum(
                        (a - b) ** 2 / (2.0 * e * e)
                        for a, b, e in zip(p, q, ells, strict=True)
                    )
                )
                self.assertLessEqual(abs(aniso[i][k] - want), REL)

    def test_wp11l_constant_length_covariance_equals_scaled_stationary(self) -> None:
        """The covariance with a nugget equals sigma_i sigma_k C + diag(v)."""
        pts = [0.0, 0.7, 1.1, 2.4, 3.0]
        sigma = [1.0, 0.5, 2.0, 1.5, 0.8]
        nug = [0.01, 0.02, 0.0, 0.05, 0.01]
        got = gibbs_covariance(sigma, pts, lambda x: 0.9, independent_variances=nug)
        corr = squared_exponential_correlation(pts, 0.9)
        for i in range(5):
            for k in range(5):
                want = sigma[i] * sigma[k] * corr[i][k] + (nug[i] if i == k else 0.0)
                self.assertLessEqual(abs(got[i][k] - want), REL * max(want, 1e-3))

    def test_wp11l_hand_evaluated_value(self) -> None:
        """Lengths 1 and 3 at distance 2: sqrt(6 / 10) exp(-4 / 10)."""
        corr = gibbs_correlation([0.0, 2.0], lambda x: 1.0 if x[0] < 1.0 else 3.0)
        want = math.sqrt(0.6) * math.exp(-0.4)
        self.assertLessEqual(abs(corr[0][1] - want), REL * want)
        self.assertEqual(corr[0][0], 1.0)
        self.assertEqual(corr[0][1], corr[1][0])
        # not stationary: the same distance with lengths 1 and 1 differs
        flat = gibbs_correlation([0.0, 2.0], lambda x: 1.0)
        self.assertLess(abs(flat[0][1] - math.exp(-2.0)), 1e-15)
        self.assertGreater(abs(flat[0][1] - corr[0][1]), 0.01)

    def test_wp11l_gram_identity_by_trapezoid(self) -> None:
        """The closed form equals the integral of h_x h_y with normal densities."""
        pts = [0.3, 1.1, 1.9, 2.2]
        lengths = {p: smooth_length((p,)) for p in pts}
        corr = gibbs_correlation(pts, smooth_length)
        step = 0.002
        grid = [-8.0 + step * j for j in range(int(18.0 / step) + 1)]

        def h(x: float, u: float) -> float:
            """Return ``(2 pi)^(1/4) sqrt(l) N(u; x, l^2 / 2)``.

            References:
                [EQ-MEAS-FUS-092]; derived here (module docstring).

            """
            ell = lengths[x]
            var = 0.5 * ell * ell
            dens = math.exp(-((u - x) ** 2) / (2.0 * var)) / math.sqrt(
                2.0 * math.pi * var
            )
            return (2.0 * math.pi) ** 0.25 * math.sqrt(ell) * dens

        for i, x in enumerate(pts):
            for k, y in enumerate(pts):
                integral = step * math.fsum(h(x, u) * h(y, u) for u in grid)
                self.assertLessEqual(abs(integral - corr[i][k]), 1e-12, (x, y))

    def test_wp11l_two_dimensions_is_hadamard_of_one_dimensional(self) -> None:
        """With one length per coordinate the matrix is a product of 1-D matrices."""
        rng = random.Random(5)
        pts = random_points(rng, 7, 2, 3.0, 0.3)

        def l0(x: Sequence[float]) -> float:
            """Return the length in coordinate 0.

            References:
                [EQ-MEAS-FUS-092]. Test length function.

            """
            return 0.3 + 0.2 * x[0]

        def l1(x: Sequence[float]) -> float:
            """Return the length in coordinate 1.

            References:
                [EQ-MEAS-FUS-092]. Test length function.

            """
            return 0.5 + 0.1 * x[1] ** 2

        both = gibbs_correlation(pts, lambda x: (l0(x), l1(x)))
        c0 = gibbs_correlation([(p[0],) for p in pts], lambda x: l0((x[0], 0.0)))
        c1 = gibbs_correlation([(p[1],) for p in pts], lambda x: l1((0.0, x[0])))
        had = [[c0[i][k] * c1[i][k] for k in range(7)] for i in range(7)]
        self.assertLess(max_abs_diff(both, had), REL)

    def test_wp11l_positive_semidefinite_on_random_point_sets(self) -> None:
        """Cholesky succeeds and the smallest eigenvalue is positive (60 sets)."""
        rng = random.Random(2026)
        smallest = []
        for trial in range(60):
            dim = 1 + trial % 3
            count = 6 + trial % 9
            pts = random_points(rng, count, dim, 12.0, 0.5)
            corr = gibbs_correlation(pts, smooth_length)
            cholesky(corr)  # raises if not positive definite
            vals, _ = symmetric_eigen(corr)
            smallest.append(min(vals))
            self.assertGreater(min(vals), 0.0)
            self.assertLessEqual(abs(sum(vals) - count), 1e-10)
        self.assertGreater(min(smallest), 1e-6)

    def test_wp11l_gibbs_matrix_is_symmetric_and_bounded(self) -> None:
        """Entries lie in (0, 1] and the matrix is exactly symmetric."""
        rng = random.Random(8)
        pts = random_points(rng, 12, 2, 3.0, 0.2)
        corr = gibbs_correlation(pts, lambda x: 0.3 + 0.4 * abs(math.cos(x[1])))
        for i in range(12):
            for k in range(12):
                self.assertEqual(corr[i][k], corr[k][i])
                self.assertGreater(corr[i][k], 0.0)
                self.assertLessEqual(corr[i][k], 1.0)

    def test_wp11l_gibbs_refusals(self) -> None:
        """Bad lengths, positions and a singular covariance are refused."""
        with self.assertRaises(ValueError):
            gibbs_correlation([0.0, 1.0], lambda x: -1.0)
        with self.assertRaises(ValueError):
            gibbs_correlation([0.0, 1.0], lambda x: float("inf"))
        with self.assertRaises(ValueError):
            gibbs_correlation([(0.0, 1.0), (1.0, 2.0)], lambda x: (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            gibbs_correlation([], lambda x: 1.0)
        with self.assertRaises(ValueError):
            gibbs_correlation([(0.0,), (1.0, 2.0)], lambda x: 1.0)
        with self.assertRaises(ValueError):
            gibbs_covariance([1.0, 1.0], [0.5, 0.5], lambda x: 1.0)
        with self.assertRaises(ValueError):
            squared_exponential_correlation([0.0, 1.0], 0.0)


class Wp11lWarpedCorrelation(unittest.TestCase):
    """The stationary correlation of warped inputs."""

    def test_wp11l_identity_warp_equals_stationary_builders(self) -> None:
        """The identity warp gives the squared-exponential and exponential builders."""
        rng = random.Random(3)
        pts = random_points(rng, 9, 2, 3.0, 0.2)
        se = warped_correlation(pts, lambda x: x, 0.7)
        ex = warped_correlation(pts, lambda x: x, 0.7, kernel="exponential")
        self.assertLess(
            max_abs_diff(se, squared_exponential_correlation(pts, 0.7)), REL
        )
        self.assertLess(max_abs_diff(ex, exponential_correlation(pts, 0.7)), REL)
        kernel = CovarianceKernel("squared_exponential", 1.0, 0.7)
        theirs = tuple(tuple(kernel(p, q) for q in pts) for p in pts)
        self.assertLess(max_abs_diff(se, theirs), REL)

    def test_wp11l_cubic_warp_matches_closed_form(self) -> None:
        """The warp x -> x^3 gives exp(-(x^3 - y^3)^2 / (2 ell^2)) entry by entry."""
        pts = [-1.2, -0.4, 0.1, 0.8, 1.3]
        corr = warped_correlation(pts, lambda x: x[0] ** 3, 0.9)
        for i, x in enumerate(pts):
            for k, y in enumerate(pts):
                want = math.exp(-((x**3 - y**3) ** 2) / (2.0 * 0.9**2))
                self.assertLessEqual(abs(corr[i][k] - want), REL)
        exp_corr = warped_correlation(
            pts, lambda x: x[0] ** 3, 0.9, kernel="exponential"
        )
        for i, x in enumerate(pts):
            for k, y in enumerate(pts):
                want = math.exp(-abs(x**3 - y**3) / 0.9)
                self.assertLessEqual(abs(exp_corr[i][k] - want), REL)

    def test_wp11l_circle_warp_is_the_periodic_kernel(self) -> None:
        """The warp x -> (cos x, sin x) gives exp(-(1 - cos d) / ell^2)."""
        pts = [0.0, 0.9, 1.7, 2.6, 4.0, 5.5]
        corr = warped_correlation(pts, lambda x: (math.cos(x[0]), math.sin(x[0])), 1.1)
        for i, x in enumerate(pts):
            for k, y in enumerate(pts):
                want = math.exp(-(1.0 - math.cos(x - y)) / 1.1**2)
                self.assertLessEqual(abs(corr[i][k] - want), REL)

    def test_wp11l_warped_is_positive_semidefinite(self) -> None:
        """Three warps on random sets: semidefinite, and definite when injective."""
        rng = random.Random(77)
        warps: list[Callable[[tuple[float, ...]], float | tuple[float, ...]]] = [
            lambda x: math.log(0.2 + x[0]),
            lambda x: (x[0] ** 2, x[0] * x[1]),
            lambda x: 1.0 / (1.0 + x[0] ** 2),
        ]
        lengths = [0.1, 0.5, 0.5]
        smallest: dict[int, list[float]] = {0: [], 1: [], 2: []}
        for trial in range(45):
            k = trial % 3
            dim = 2 if k == 1 else 1
            pts = random_points(rng, 8 + trial % 5, dim, 10.0, 0.4)
            corr = warped_correlation(pts, warps[k], lengths[k])
            vals, _ = symmetric_eigen(corr)
            smallest[k].append(min(vals))
            self.assertGreater(min(vals), -1e-12)
            if k < 2:
                # injective warps (x > 0): positive definite, Cholesky succeeds
                cholesky(corr)
                self.assertGreater(min(vals), 1e-6)
        # the third warp compresses the inputs into (0, 1], so its matrix is
        # numerically singular but still semidefinite
        self.assertLess(max(smallest[2]), 1e-10)

    def test_wp11l_warped_covariance_and_refusals(self) -> None:
        """Scaling with a nugget, and refusals of kernel, length and duplicates."""
        pts = [0.0, 0.5, 1.0, 1.5]
        sigma = [1.0, 2.0, 0.5, 1.0]
        got = warped_covariance(
            sigma, pts, lambda x: x[0] ** 2, 0.6, independent_variances=[0.1] * 4
        )
        corr = warped_correlation(pts, lambda x: x[0] ** 2, 0.6)
        for i in range(4):
            for k in range(4):
                want = sigma[i] * sigma[k] * corr[i][k] + (0.1 if i == k else 0.0)
                self.assertLessEqual(abs(got[i][k] - want), REL * max(want, 1e-3))
        with self.assertRaises(ValueError):
            warped_correlation(pts, lambda x: x, 0.6, kernel="matern")
        with self.assertRaises(ValueError):
            warped_correlation(pts, lambda x: x, -1.0)
        with self.assertRaises(ValueError):
            warped_correlation(pts, lambda x: float("nan"), 0.6)
        with self.assertRaises(ValueError):
            warped_covariance([1.0, 1.0], [0.0, 0.0], lambda x: x, 0.6)


def invert(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the inverse by Gauss-Jordan elimination with partial pivoting.

    Args:
        matrix: Square non-singular matrix.

    Returns:
        The inverse (an independent route to ``cholesky``-based solves).

    References:
        [EQ-MEAS-FUS-094]. Oracle linear algebra.

    """
    n = len(matrix)
    a = [
        [float(v) for v in row] + [1.0 if i == j else 0.0 for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        d = a[col][col]
        a[col] = [v / d for v in a[col]]
        for r in range(n):
            if r != col:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col], strict=True)]
    return [row[n:] for row in a]


def information_form(
    cov: Sequence[Sequence[float]],
    observed: Sequence[int],
    y: Sequence[float],
    noise: Sequence[float],
) -> tuple[list[float], list[list[float]]]:
    """Return the posterior mean and covariance through precisions.

    Args:
        cov: Prior covariance ``K`` (positive definite).
        observed: Observed indices.
        y: Readings.
        noise: Noise variances (positive).

    Returns:
        ``Lambda^-1 H' R^-1 y`` and ``Lambda^-1`` with
        ``Lambda = K^-1 + H' R^-1 H`` for a zero prior mean.

    References:
        [EQ-MEAS-FUS-094]. Oracle route, information form.

    """
    n = len(cov)
    lam = invert(cov)
    rhs = [0.0] * n
    for o, yo, v in zip(observed, y, noise, strict=True):
        lam[o][o] += 1.0 / v
        rhs[o] += yo / v
    post = invert(lam)
    mean = [sum(post[i][j] * rhs[j] for j in range(n)) for i in range(n)]
    return mean, post


def sequential_updates(
    cov: Sequence[Sequence[float]],
    observed: Sequence[int],
    y: Sequence[float],
    noise: Sequence[float],
) -> tuple[list[float], list[list[float]]]:
    """Return the posterior by one scalar Kalman update per reading.

    Args:
        cov: Prior covariance.
        observed: Observed indices, used in the given order.
        y: Readings.
        noise: Noise variances.

    Returns:
        Posterior mean and covariance for a zero prior mean.

    References:
        [EQ-MEAS-FUS-094]. Oracle route, sequential conditioning.

    """
    n = len(cov)
    m = [0.0] * n
    p = [[float(v) for v in row] for row in cov]
    for o, yo, v in zip(observed, y, noise, strict=True):
        s = p[o][o] + v
        gain = [p[i][o] / s for i in range(n)]
        innov = yo - m[o]
        m = [m[i] + gain[i] * innov for i in range(n)]
        col = [p[i][o] for i in range(n)]
        p = [[p[i][j] - gain[i] * col[j] for j in range(n)] for i in range(n)]
    return m, p


class Wp11lFieldPosterior(unittest.TestCase):
    """The posterior of a field under each builder against dense conditioning."""

    def setUp(self) -> None:
        """Build one prior covariance per builder on nine points."""
        rng = random.Random(41)
        self.pts = sorted(random_points(rng, 9, 1, 8.0, 0.3))
        self.sigma = [1.0 + 0.1 * i for i in range(9)]
        self.priors = {
            "gibbs": gibbs_covariance(
                self.sigma, self.pts, smooth_length, independent_variances=[0.01] * 9
            ),
            "warped": warped_covariance(
                self.sigma,
                self.pts,
                lambda x: math.log(0.5 + x[0]),
                0.35,
                independent_variances=[0.01] * 9,
            ),
        }
        self.observed = [7, 1, 4, 0, 6]
        self.y = [0.8, -0.3, 1.1, 0.2, -0.9]
        self.noise = [0.05, 0.1, 0.08, 0.2, 0.05]

    def test_wp11l_posterior_equals_information_form(self) -> None:
        """Posterior mean and covariance equal the information form to 1e-9."""
        for name, cov in self.priors.items():
            post = gaussian_field_posterior(cov, self.observed, self.y, self.noise)
            mean, pcov = information_form(cov, self.observed, self.y, self.noise)
            for a, b in zip(post.mean, mean, strict=True):
                self.assertLessEqual(abs(a - b), 1e-9 * max(1.0, abs(b)), name)
            self.assertLess(max_abs_diff(post.covariance, pcov), 1e-9, name)

    def test_wp11l_posterior_equals_sequential_scalar_updates(self) -> None:
        """The batch posterior equals scalar updates in two different orders."""
        for name, cov in self.priors.items():
            post = gaussian_field_posterior(cov, self.observed, self.y, self.noise)
            order = [3, 0, 4, 2, 1]
            m1, p1 = sequential_updates(
                cov,
                [self.observed[i] for i in order],
                [self.y[i] for i in order],
                [self.noise[i] for i in order],
            )
            m2, p2 = sequential_updates(cov, self.observed, self.y, self.noise)
            for a, b, c in zip(post.mean, m1, m2, strict=True):
                self.assertLessEqual(abs(a - b), 1e-10, name)
                self.assertLessEqual(abs(a - c), 1e-10, name)
            self.assertLess(max_abs_diff(post.covariance, p1), 1e-10, name)
            self.assertLess(max_abs_diff(post.covariance, p2), 1e-10, name)

    def test_wp11l_posterior_with_prior_mean_and_no_readings(self) -> None:
        """A prior mean shifts the posterior; no readings return the prior."""
        cov = self.priors["gibbs"]
        none = gaussian_field_posterior(cov, [], [], [], prior_mean=[0.5] * 9)
        self.assertEqual(none.mean, (0.5,) * 9)
        self.assertLess(max_abs_diff(none.covariance, cov), 1e-15)
        shifted = gaussian_field_posterior(
            cov,
            self.observed,
            [v + 0.5 for v in self.y],
            self.noise,
            prior_mean=[0.5] * 9,
        )
        base = gaussian_field_posterior(cov, self.observed, self.y, self.noise)
        for a, b in zip(shifted.mean, base.mean, strict=True):
            self.assertLessEqual(abs(a - (b + 0.5)), 1e-12)

    def test_wp11l_posterior_interpolates_and_shrinks(self) -> None:
        """Small noise reproduces the readings and the variance never rises."""
        cov = self.priors["gibbs"]
        post = gaussian_field_posterior(cov, self.observed, self.y, [1e-8] * 5)
        for o, yo in zip(self.observed, self.y, strict=True):
            self.assertLess(abs(post.mean[o] - yo), 1e-5)
        for i in range(9):
            self.assertLessEqual(post.covariance[i][i], cov[i][i] + 1e-12)

    def test_wp11l_rough_region_has_larger_posterior_variance(self) -> None:
        """A short length scale leaves the field less certain between readings."""
        pts = [-3.0, -2.0, -1.0, 1.0, 2.0, 3.0, -2.5, -1.5, 2.5, 1.5]
        # short length on the right, long on the left, same sigma and nugget
        cov = gibbs_covariance(
            [1.0] * 10,
            pts,
            lambda x: 0.35 if x[0] > 0.0 else 1.4,
            independent_variances=[1e-4] * 10,
        )
        post = gaussian_field_posterior(cov, [0, 1, 2, 3, 4, 5], [0.0] * 6, [1e-4] * 6)
        smooth_mid = post.covariance[6][6]  # -2.5, between -3 and -2
        rough_mid = post.covariance[8][8]  # 2.5, between 2 and 3
        self.assertLess(smooth_mid, 0.01)
        self.assertGreater(rough_mid, 0.2)
        self.assertGreater(rough_mid, 20.0 * smooth_mid)

    def test_wp11l_seeded_coverage_of_the_posterior(self) -> None:
        """Draws from the prior: 95 % intervals cover in 0.95 within 3 MCSE."""
        for name, cov in self.priors.items():
            chol = cholesky(cov)
            rng = random.Random(1203 if name == "gibbs" else 1204)
            unobserved = [i for i in range(9) if i not in self.observed]
            per_draw = []
            sq_ratio = []
            for _ in range(400):
                z = [rng.gauss(0.0, 1.0) for _ in range(9)]
                f = [sum(chol[i][j] * z[j] for j in range(i + 1)) for i in range(9)]
                y = [
                    f[o] + rng.gauss(0.0, math.sqrt(v))
                    for o, v in zip(self.observed, self.noise, strict=True)
                ]
                post = gaussian_field_posterior(cov, self.observed, y, self.noise)
                hits = 0
                ratio = 0.0
                for i in unobserved:
                    sd = math.sqrt(post.covariance[i][i])
                    hits += abs(f[i] - post.mean[i]) <= 1.96 * sd
                    ratio += ((f[i] - post.mean[i]) / sd) ** 2
                per_draw.append(hits / len(unobserved))
                sq_ratio.append(ratio / len(unobserved))
            reps = len(per_draw)
            cover = sum(per_draw) / reps
            sd_cover = math.sqrt(sum((c - cover) ** 2 for c in per_draw) / (reps - 1))
            self.assertLess(abs(cover - 0.95), 3.0 * sd_cover / math.sqrt(reps), name)
            mean_ratio = sum(sq_ratio) / reps
            sd_ratio = math.sqrt(
                sum((c - mean_ratio) ** 2 for c in sq_ratio) / (reps - 1)
            )
            self.assertLess(
                abs(mean_ratio - 1.0), 3.0 * sd_ratio / math.sqrt(reps), name
            )

    def test_wp11l_field_posterior_refusals(self) -> None:
        """Repeated or out-of-range indices and bad shapes are refused."""
        cov = self.priors["gibbs"]
        with self.assertRaises(ValueError):
            gaussian_field_posterior(cov, [1, 1], [0.0, 0.0], [0.1, 0.1])
        with self.assertRaises(ValueError):
            gaussian_field_posterior(cov, [9], [0.0], [0.1])
        with self.assertRaises(ValueError):
            gaussian_field_posterior(cov, [1], [0.0, 1.0], [0.1])
        with self.assertRaises(ValueError):
            gaussian_field_posterior(cov, [1], [0.0], [-0.1])
        with self.assertRaises(ValueError):
            gaussian_field_posterior([[1.0, 0.0]], [0], [0.0], [0.1])
        with self.assertRaises(ValueError):
            gaussian_field_posterior(cov, [1], [float("nan")], [0.1])


if __name__ == "__main__":
    unittest.main()
