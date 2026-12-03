"""Tests for the fully symmetric cubature rules of degree nine.

Work package 11 of the measurement roadmap has no stored fixture for this
addition, so no test name carries an ``FX-`` identifier (the oracle names
start with ``wp11p``). Every expected number is a closed form recomputed in
the test or an independent route:

* the exact Gaussian moment of every monomial (a product of double
  factorials written from ``math.factorial``, Isserlis moments, classical)
  for the exhaustive exactness test of degree nine, evaluated on the points
  and weights of the rule and not on its orbit formulas;
* the exact moments at degree ten, to show that the degree is exactly nine;
* images of the points under every adjacent transposition, the cyclic shift
  and every single sign change, compared as weighted point sets;
* dense tensor Gauss-Hermite quadrature of high order for the mean and the
  covariance of smooth nonlinear maps, with the degree-seven rule as the
  comparison;
* the five-point Gauss-Hermite rule for the solver in one dimension.

References:
    [EQ-MEAS-FUS-130], [EQ-MEAS-FUS-131].

"""

from __future__ import annotations

import itertools
import math
import unittest
from collections.abc import Callable, Sequence

from probstat.measurement import (
    cubature7_transform,
    cubature9_expectation,
    cubature9_transform,
    ninth_degree_rule,
    solve_ninth_degree_rule,
)
from probstat.uq.gum_bayes_correlated import gauss_hermite_rule

REL = 1e-12


def double_factorial_odd(k: int) -> int:
    """Return ``(2 k - 1)!! = (2 k)! / (2^k k!)``.

    Args:
        k: Non-negative integer.

    Returns:
        The product of the odd numbers up to ``2 k - 1``.

    References:
        [EQ-MEAS-FUS-130]. Oracle for the standard normal moments.

    """
    return math.factorial(2 * k) // (2**k * math.factorial(k))


def normal_monomial_moment(exponents: Sequence[int]) -> float:
    """Return ``E prod xi_i^{a_i}`` for independent standard normals.

    Args:
        exponents: The exponents ``a_i``.

    Returns:
        Zero when an exponent is odd, else ``prod (a_i - 1)!!``.

    References:
        [EQ-MEAS-FUS-130]. Oracle for the exactness test.

    """
    if any(a % 2 for a in exponents):
        return 0.0
    return float(math.prod(double_factorial_odd(a // 2) for a in exponents))


def exponent_tuples(n: int, degree: int) -> list[tuple[int, ...]]:
    """Return every exponent tuple of total degree ``degree``.

    Args:
        n: Number of variables.
        degree: Total degree.

    Returns:
        The tuples, ``C(n + degree - 1, degree)`` of them.

    References:
        [EQ-MEAS-FUS-130]. No mathematical equation is evaluated.

    """
    if n == 1:
        return [(degree,)]
    return [
        (a, *rest)
        for a in range(degree + 1)
        for rest in exponent_tuples(n - 1, degree - a)
    ]


def power_table(n: int, top: int) -> tuple[list[list[list[float]]], list[float]]:
    """Return ``x_ij^e`` for every point of the rule, ``e = 0 .. top``.

    Args:
        n: Dimension.
        top: Largest exponent.

    Returns:
        The table ``table[i][j][e]`` and the weights.

    References:
        [EQ-MEAS-FUS-130]. No mathematical equation is evaluated.

    """
    rule = ninth_degree_rule(n)
    table = [[[x**e for e in range(top + 1)] for x in p] for p in rule.points]
    return table, list(rule.weights)


def rule_monomials(
    n: int, max_degree: int, table: list, weights: list
) -> dict[tuple[int, ...], float]:
    """Return the rule's value of every monomial of total degree <= ``max_degree``.

    The partial products over the points are carried down the tree of exponent
    tuples, so each monomial costs one multiplication per point.

    Args:
        n: Dimension.
        max_degree: Largest total degree.
        table: Output of :func:`power_table`.
        weights: The weights.

    Returns:
        ``sum_i w_i prod_j x_ij^{a_j}`` for every exponent tuple.

    References:
        [EQ-MEAS-FUS-130].

    """
    out: dict[tuple[int, ...], float] = {}

    def descend(prefix: tuple[int, ...], partial: list[float], used: int) -> None:
        """Extend ``prefix`` by one exponent in every allowed way.

        Args:
            prefix: Exponents chosen so far.
            partial: Weighted partial products at the points.
            used: Total degree of ``prefix``.

        References:
            [EQ-MEAS-FUS-130]. No mathematical equation is evaluated.

        """
        j = len(prefix)
        if j == n:
            out[prefix] = math.fsum(partial)
            return
        for a in range(max_degree - used + 1):
            nxt = [p * row[j][a] for p, row in zip(partial, table, strict=True)]
            descend((*prefix, a), nxt, used + a)

    descend((), list(weights), 0)
    return out


def tensor_gauss_hermite_moments(
    f: Callable[[list[float]], list[float]],
    mean: Sequence[float],
    chol: Sequence[Sequence[float]],
    order: int,
) -> tuple[list[float], list[list[float]]]:
    """Return mean and covariance of ``f(x)``, ``x ~ N(mean, L L')``, by quadrature.

    Args:
        f: Vector-valued function.
        mean: Mean.
        chol: Lower Cholesky factor ``L``.
        order: Nodes per dimension.

    Returns:
        The tensor Gauss-Hermite mean and covariance with ``order^n`` nodes.

    References:
        [EQ-MEAS-GUM-074] for the one-dimensional rule.

    """
    nodes, weights = gauss_hermite_rule(order)
    n = len(mean)
    values: list[tuple[float, list[float]]] = []
    for idx in itertools.product(range(order), repeat=n):
        wt = math.prod(weights[i] for i in idx)
        z = [nodes[i] for i in idx]
        x = [mean[a] + sum(chol[a][b] * z[b] for b in range(n)) for a in range(n)]
        values.append((wt, f(x)))
    width = len(values[0][1])
    mu = [math.fsum(wt * v[j] for wt, v in values) for j in range(width)]
    cov = [
        [
            math.fsum(wt * (v[a] - mu[a]) * (v[b] - mu[b]) for wt, v in values)
            for b in range(width)
        ]
        for a in range(width)
    ]
    return mu, cov


def cholesky_lower(matrix: Sequence[Sequence[float]]) -> list[list[float]]:
    """Return the lower Cholesky factor of a small positive definite matrix.

    Args:
        matrix: Symmetric positive definite matrix.

    Returns:
        ``L`` with ``L L' = matrix``.

    References:
        [EQ-MEAS-FUS-131]. Classical algorithm, written out for the oracle.

    """
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = matrix[i][j] - sum(lower[i][k] * lower[j][k] for k in range(j))
            lower[i][j] = math.sqrt(s) if i == j else s / lower[j][j]
    return lower


def nonlinear_map(x: list[float]) -> list[float]:
    """Return a smooth two-output nonlinear map of any dimension >= 2.

    Args:
        x: The state.

    Returns:
        ``(sin(x_0) + 0.4 x_1 x_{-1} + exp(0.25 x_0 - 0.15 x_{-1}),
        cos(x_1 + 0.5 x_{-1}) + 0.1 x_0^2)``.

    References:
        [EQ-MEAS-FUS-131]. Test map.

    """
    last = x[-1]
    return [
        math.sin(x[0]) + 0.4 * x[1] * last + math.exp(0.25 * x[0] - 0.15 * last),
        math.cos(x[1] + 0.5 * last) + 0.1 * x[0] ** 2,
    ]


def max_difference(
    got: tuple[Sequence[float], Sequence[Sequence[float]]],
    ref: tuple[Sequence[float], Sequence[Sequence[float]]],
) -> float:
    """Return the largest absolute difference of means and covariances.

    Args:
        got: ``(mean, covariance)`` under test.
        ref: Reference ``(mean, covariance)``.

    Returns:
        The maximum over all entries.

    References:
        [EQ-MEAS-FUS-131]. No mathematical equation is evaluated.

    """
    d_mean = max(abs(a - b) for a, b in zip(got[0], ref[0], strict=True))
    d_cov = max(
        abs(a - b)
        for ra, rb in zip(got[1], ref[1], strict=True)
        for a, b in zip(ra, rb, strict=True)
    )
    return max(d_mean, d_cov)


COVARIANCES = {
    2: [[0.8, 0.2], [0.2, 0.6]],
    3: [[0.8, 0.2, -0.1], [0.2, 0.6, 0.15], [-0.1, 0.15, 0.5]],
    4: [
        [0.8, 0.2, -0.1, 0.05],
        [0.2, 0.6, 0.15, 0.0],
        [-0.1, 0.15, 0.5, 0.1],
        [0.05, 0.0, 0.1, 0.4],
    ],
}
MEANS = {2: [0.3, -0.2], 3: [0.3, -0.2, 0.1], 4: [0.3, -0.2, 0.1, 0.25]}
GH_ORDER = {2: 24, 3: 14, 4: 10}


class Wp11pDegreeNineRule(unittest.TestCase):
    """Exactness, structure and use of the degree-nine rules."""

    def test_wp11p_every_monomial_up_to_degree_nine_n1_to_6(self) -> None:
        """All monomials of degree <= 9 equal the Gaussian moment (n = 1..6)."""
        counts = []
        for n in range(1, 7):
            table, weights = power_table(n, 10)
            values = rule_monomials(n, 9, table, weights)
            for ex, got in values.items():
                exact = normal_monomial_moment(ex)
                self.assertLessEqual(
                    abs(got - exact), REL * max(1.0, abs(exact)), (n, ex)
                )
            counts.append(len(values))
        self.assertEqual(counts, [math.comb(n + 9, 9) for n in range(1, 7)])
        self.assertEqual(counts, [10, 55, 220, 715, 2002, 5005])

    def test_wp11p_not_exact_at_degree_ten(self) -> None:
        """Some even monomial of degree 10 is wrong by a large margin (n = 1..6)."""
        for n in range(1, 7):
            table, weights = power_table(n, 10)
            values = rule_monomials(n, 10, table, weights)
            worst = 0.0
            for ex in exponent_tuples(n, 10):
                if any(a % 2 for a in ex):
                    continue
                exact = normal_monomial_moment(ex)
                worst = max(worst, abs(values[ex] - exact) / exact)
            self.assertGreater(worst, 1e-3, n)

    def test_wp11p_stored_residuals_and_counts(self) -> None:
        """The rule's own residuals are small and the point counts are stated."""
        counts = []
        negative = []
        for n in range(1, 7):
            rule = ninth_degree_rule(n)
            self.assertLess(max(abs(v) for v in rule.residuals), 1e-13, n)
            self.assertEqual(len(rule.residuals), len(rule.classes))
            self.assertLessEqual(
                abs(math.fsum(rule.weights) - 1.0), 1e-15 * len(rule.weights)
            )
            self.assertEqual(rule.has_negative_weight, any(w < 0 for w in rule.weights))
            self.assertAlmostEqual(
                rule.negative_mass,
                math.fsum(-w for w in rule.weights if w < 0),
                places=15,
            )
            counts.append(len(rule.points))
            negative.append(rule.has_negative_weight)
        self.assertEqual(counts, COUNTS)
        self.assertEqual(negative, NEGATIVE)

    def test_wp11p_one_dimension_is_five_point_gauss_hermite(self) -> None:
        """The solver in one dimension returns the five-point Gauss-Hermite rule."""
        rule = solve_ninth_degree_rule(1, seed=0, restarts=10)
        nodes, weights = gauss_hermite_rule(5)
        got = sorted(zip(rule.points, rule.weights, strict=True))
        for (p, w), x, v in zip(got, nodes, weights, strict=True):
            self.assertAlmostEqual(p[0], x, delta=1e-12)
            self.assertAlmostEqual(w, v, delta=1e-12)
        stored = ninth_degree_rule(1)
        self.assertEqual(len(stored.points), 5)
        for p, x in zip(sorted(stored.points), nodes, strict=True):
            self.assertAlmostEqual(p[0], x, delta=1e-12)

    def test_wp11p_solver_reproduces_a_valid_rule_in_two_dimensions(self) -> None:
        """A seeded multistart in two dimensions gives a degree-nine rule.

        The documented provenance of the stored rule is seed 0 with 40
        restarts (about 14 s); seed 2 with 10 restarts reaches the same rule
        (the two axis orbits come out in the other order, so the comparison
        sorts) in about 2 s, which keeps the file inside its time budget.
        """
        rule = solve_ninth_degree_rule(2, seed=SEED_N2, restarts=RESTARTS_N2)
        self.assertEqual(len(rule.points), 20)
        self.assertLess(max(abs(v) for v in rule.residuals), 1e-13)
        self.assertFalse(rule.has_negative_weight)
        stored = ninth_degree_rule(2)
        got = sorted(rule.orbit_weights)
        want = sorted(stored.orbit_weights)
        for a, b in zip(got, want, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-12)
        got_r = sorted(v for rs in rule.orbit_radii for v in rs)
        want_r = sorted(v for rs in stored.orbit_radii for v in rs)
        for a, b in zip(got_r, want_r, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-10)

    def test_wp11p_invariance_under_permutations_and_sign_changes(self) -> None:
        """The weighted point set is mapped to itself by the symmetry group."""
        for n in range(2, 7):
            rule = ninth_degree_rule(n)
            reference = {
                tuple(round(c, 10) + 0.0 for c in p): w
                for p, w in zip(rule.points, rule.weights, strict=True)
            }
            self.assertEqual(len(reference), len(rule.points), n)
            operations: list[Callable[[Sequence[float]], tuple[float, ...]]] = []
            for i in range(n - 1):

                def swap(p: Sequence[float], i: int = i) -> tuple[float, ...]:
                    q = list(p)
                    q[i], q[i + 1] = q[i + 1], q[i]
                    return tuple(q)

                operations.append(swap)

            def shift(p: Sequence[float]) -> tuple[float, ...]:
                return (*p[1:], p[0])

            operations.append(shift)
            for i in range(n):

                def flip(p: Sequence[float], i: int = i) -> tuple[float, ...]:
                    q = list(p)
                    q[i] = -q[i]
                    return tuple(q)

                operations.append(flip)
            for op in operations:
                for p, w in zip(rule.points, rule.weights, strict=True):
                    image = tuple(round(c, 10) + 0.0 for c in op(p))
                    self.assertIn(image, reference, (n, p))
                    self.assertEqual(reference[image], w, (n, p))

    def test_wp11p_linear_map_is_exact(self) -> None:
        """A linear map gives A m, A P A' and P A' (n = 3, non-diagonal P)."""
        mean = MEANS[3]
        cov = COVARIANCES[3]
        a = [[1.0, -2.0, 0.5], [0.3, 0.7, -1.1]]
        res = cubature9_transform(
            lambda x: [sum(r * v for r, v in zip(row, x, strict=True)) for row in a],
            mean,
            cov,
        )
        for i in range(2):
            self.assertAlmostEqual(
                res.mean[i], sum(a[i][k] * mean[k] for k in range(3)), delta=1e-13
            )
            for j in range(2):
                exact = sum(
                    a[i][k] * cov[k][m] * a[j][m] for k in range(3) for m in range(3)
                )
                self.assertAlmostEqual(res.covariance[i][j], exact, delta=1e-12)
            for k in range(3):
                exact = sum(cov[k][m] * a[i][m] for m in range(3))
                self.assertAlmostEqual(res.cross_covariance[k][i], exact, delta=1e-12)

    def test_wp11p_expectation_of_a_degree_nine_polynomial(self) -> None:
        """``E x^9 + x^8`` of a scalar normal equals its closed form."""
        mean, var = 0.4, 0.7
        got = cubature9_expectation(
            lambda x: [x[0] ** 9 + x[0] ** 8 + x[1] ** 2],
            [mean, 0.0],
            [[var, 0.0], [0.0, 1.0]],
        )
        # E (m + s z)^k = sum_j C(k, 2j) m^(k-2j) s^(2j) (2j-1)!!, written here
        s2 = var

        def moment(k: int) -> float:
            return sum(
                math.comb(k, 2 * j)
                * mean ** (k - 2 * j)
                * s2**j
                * double_factorial_odd(j)
                for j in range(k // 2 + 1)
            )

        self.assertAlmostEqual(got[0], moment(9) + moment(8) + 1.0, delta=1e-12 * 50)

    def test_wp11p_nonlinear_maps_against_tensor_gauss_hermite(self) -> None:
        """Mean and covariance of a smooth map beat degree seven against quadrature."""
        rows = []
        for n in (2, 3, 4):
            mean, cov = MEANS[n], COVARIANCES[n]
            chol = cholesky_lower(cov)
            ref = tensor_gauss_hermite_moments(nonlinear_map, mean, chol, GH_ORDER[n])
            ref_low = tensor_gauss_hermite_moments(
                nonlinear_map, mean, chol, GH_ORDER[n] - 2
            )
            ref_error = max_difference(ref_low, ref)
            r9 = cubature9_transform(nonlinear_map, mean, cov)
            r7 = cubature7_transform(nonlinear_map, mean, cov)
            e9 = max_difference((r9.mean, r9.covariance), ref)
            e7 = max_difference((r7.mean, r7.covariance), ref)
            rows.append((n, e7, e9, ref_error))
            self.assertLess(e9, e7, (n, e7, e9))
            self.assertLess(ref_error, e9 / 3.0, (n, ref_error, e9))
        self.assertEqual(len(rows), 3)

    def test_wp11p_refusals(self) -> None:
        """Dimensions without a rule, wrong types and bad inputs are refused."""
        for bad in (0, 7, 12, -1):
            with self.assertRaises(ValueError):
                ninth_degree_rule(bad)
        with self.assertRaises(ValueError):
            ninth_degree_rule(True)
        with self.assertRaises(ValueError):
            ninth_degree_rule(2.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            solve_ninth_degree_rule(7)
        with self.assertRaises(ValueError):
            solve_ninth_degree_rule(2, restarts=0)
        with self.assertRaises(ValueError):
            solve_ninth_degree_rule(2, seed=0, restarts=1, max_iter=1)
        for bad_kwargs in (
            {"restarts": 2.5},
            {"max_iter": 3.5},
            {"restarts": True},
            {"radius_limit": math.inf},
            {"radius_limit": math.nan},
            {"radius_limit": 0.0},
            {"seed": 1.5},
        ):
            with self.assertRaises(ValueError, msg=str(bad_kwargs)):
                solve_ninth_degree_rule(1, **bad_kwargs)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            cubature9_transform(lambda x: [x[0]], [0.0], [[1.0, 0.0], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            cubature9_transform(
                lambda x: [x[0]] if x[0] > 0 else [x[0], 1.0],
                [0.0, 0.0],
                [[1.0, 0.0], [0.0, 1.0]],
            )
        with self.assertRaises(ValueError):
            cubature9_transform(lambda x: [x[0]], [0.0] * 7, _identity(7))

    def test_wp11p_negative_weight_can_give_negative_variance(self) -> None:
        """With a negative weight the variance of a peaked map can be negative."""
        n = 3
        rule = ninth_degree_rule(n)
        self.assertLess(rule.orbit_weights[1], 0.0)
        radius = rule.orbit_radii[1][0]

        def peaked(x: Sequence[float]) -> list[float]:
            q = math.fsum(v * v for v in x)
            return [math.exp(-((q - radius**2) ** 2) / NEGATIVE_VARIANCE_WIDTH)]

        res = cubature9_transform(peaked, [0.0] * n, _identity(n))
        self.assertLess(res.covariance[0][0], 0.0)


class Wp11pPositiveBump(unittest.TestCase):
    """A positive map peaked at the mean under the negative origin weight."""

    def test_wp11p_bump_gives_negative_variance_and_mean_n5_n6(self) -> None:
        """``exp(-c |x|^2)``, ``x ~ N(0, I)``: exact mean (1 + 2c)^(-n/2).

        The exact second moment is (1 + 4c)^(-n/2) (classical Gaussian
        integral, written here). From n = 5 the origin weight is negative, the
        flag reports the indefinite covariance, and the degree-seven rule is
        closer to the closed form.
        """
        for n, c in ((5, 0.5), (6, 1.0)):
            self.assertLess(ninth_degree_rule(n).orbit_weights[0], 0.0)

            def bump(x: Sequence[float], c: float = c) -> list[float]:
                return [math.exp(-c * math.fsum(v * v for v in x))]

            exact_mean = (1.0 + 2.0 * c) ** (-n / 2)
            exact_var = (1.0 + 4.0 * c) ** (-n / 2) - exact_mean**2
            self.assertGreater(exact_var, 0.0)
            r9 = cubature9_transform(bump, [0.0] * n, _identity(n))
            r7 = cubature7_transform(bump, [0.0] * n, _identity(n))
            self.assertLess(r9.covariance[0][0], 0.0, (n, c))
            self.assertFalse(r9.covariance_psd, (n, c))
            self.assertTrue(r7.covariance[0][0] > 0.0)
            self.assertLess(
                abs(r7.mean[0] - exact_mean), abs(r9.mean[0] - exact_mean), (n, c)
            )
            if n == 6:
                self.assertLess(r9.mean[0], 0.0)

    def test_wp11p_flag_is_true_for_a_linear_map(self) -> None:
        """A linear map has a positive semidefinite covariance (flag True)."""
        res = cubature9_transform(lambda x: [x[0] + x[1]], [0.0] * 3, _identity(3))
        self.assertTrue(res.covariance_psd)


def _identity(n: int) -> list[list[float]]:
    """Return the identity matrix of order ``n``.

    Args:
        n: Order.

    Returns:
        The ``n x n`` identity.

    References:
        [EQ-MEAS-FUS-131]. No mathematical equation is evaluated.

    """
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


COUNTS = [5, 20, 57, 137, 253, 429]
NEGATIVE = [False, False, True, True, True, True]
SEED_N2 = 2
RESTARTS_N2 = 10
NEGATIVE_VARIANCE_WIDTH = 0.5

if __name__ == "__main__":
    unittest.main()
