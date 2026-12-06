"""Tests for the directional positive Gaussian cubature.

Every expected number is a closed form recomputed in the test:

* exact Gaussian moments of monomials (products of odd double factorials,
  Isserlis moments, classical) on the original coordinates;
* the product structure ``p(u'z) q(B'z)``, whose expectation factors because
  ``u'z`` and the projection of ``z`` onto the complement are independent:
  ``E (u'z)^r = (r - 1)!!`` and, for a fixed ``c``, ``(c'w)^k`` with
  ``w = (I - u u') z`` is ``N(0, |P c|^2)`` to the power ``k``;
* linear maps, whose image moments are known in closed form.

References:
    [EQ-MEAS-FUS-156], [EQ-MEAS-FUS-155].

"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    DirectionalRule,
    directional_cubature_transform,
    directional_gaussian_rule,
    positive_cubature_transform,
    positive_gaussian_rule,
)


def odd_factorial(k: int) -> int:
    """Return ``(k - 1)!!`` for even ``k``, the standard normal moment.

    Args:
        k: A non-negative even integer.

    Returns:
        ``E Z^k`` for ``Z ~ N(0, 1)``.

    References:
        [EQ-MEAS-FUS-156]. Oracle (classical).

    """
    return math.prod(range(k - 1, 0, -2))


def monomial_moment(exponents: Sequence[int]) -> float:
    """Return ``E prod z_i^(a_i)`` for independent standard normals.

    Args:
        exponents: The exponents.

    Returns:
        The product of ``(a_i - 1)!!`` or zero when one exponent is odd.

    References:
        [EQ-MEAS-FUS-156]. Oracle (Isserlis moments, classical).

    """
    if any(a % 2 for a in exponents):
        return 0.0
    return float(math.prod(odd_factorial(a) for a in exponents))


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    """Return the inner product.

    Args:
        a: A vector.
        b: A vector of the same length.

    Returns:
        ``a'b``.

    References:
        [EQ-MEAS-FUS-156]. No mathematical equation is evaluated.

    """
    return math.fsum(x * y for x, y in zip(a, b, strict=True))


def expectation(rule: DirectionalRule, g: object) -> float:
    """Return ``sum_i w_i g(x_i)`` on a rule.

    Args:
        rule: The rule.
        g: Scalar function of a point.

    Returns:
        The weighted sum.

    References:
        [EQ-MEAS-FUS-156]. No mathematical equation is evaluated.

    """
    assert callable(g)
    return math.fsum(w * g(x) for w, x in zip(rule.weights, rule.points, strict=True))


def random_direction(n: int, seed: int) -> list[float]:
    """Return a seeded random non-axis direction.

    Args:
        n: Dimension.
        seed: Seed.

    Returns:
        A vector with all entries non-zero.

    References:
        [EQ-MEAS-FUS-156]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    return [rng.uniform(0.3, 1.5) * rng.choice((-1.0, 1.0)) for _ in range(n)]


class DirectionalRuleTests(unittest.TestCase):
    """Structure and exactness of ``directional_gaussian_rule``."""

    def test_positive_weights_count_and_unit_direction(self) -> None:
        """Weights are positive and sum to one; the point count is a product."""
        for n, line, deg in ((6, 15, 3), (4, 5, 5), (7, 3, 7), (2, 1, 3)):
            rule = directional_gaussian_rule(random_direction(n, n), line, deg)
            complement = positive_gaussian_rule(n - 1, deg)
            self.assertEqual(len(rule.points), line * len(complement.points))
            self.assertEqual(len(rule.weights), len(rule.points))
            self.assertTrue(all(w > 0.0 for w in rule.weights))
            self.assertAlmostEqual(math.fsum(rule.weights), 1.0, places=14)
            self.assertAlmostEqual(dot(rule.direction, rule.direction), 1.0, places=14)
            self.assertEqual((rule.line_points, rule.complement_degree), (line, deg))
        self.assertEqual(
            len(directional_gaussian_rule(random_direction(6, 1), 15, 3).points), 150
        )

    def test_gauss_hermite_moments_along_direction(self) -> None:
        """The line marginal reproduces the Gaussian moments up to ``2 m - 1``."""
        for line in (1, 2, 5, 15, 40, 100):
            rule = directional_gaussian_rule((0.6, 0.0, -0.8), line, 3)
            for k in range(0, line):
                if 2 * k > 60:
                    break
                got = expectation(
                    rule, lambda x, k=k, u=rule.direction: dot(x, u) ** (2 * k)
                )
                self.assertAlmostEqual(got / odd_factorial(2 * k), 1.0, places=11)
            self.assertAlmostEqual(
                expectation(rule, lambda x, u=rule.direction: dot(x, u)), 0.0, places=12
            )

    def test_axis_directions_use_the_axis_as_the_line(self) -> None:
        """A coordinate axis as direction gives the axis as the line."""
        for sign in (1.0, -1.0):
            rule = directional_gaussian_rule((sign, 0.0, 0.0), 4, 3)
            got = expectation(rule, lambda x: x[0] ** 4)
            self.assertAlmostEqual(got, 3.0, places=12)
            self.assertAlmostEqual(expectation(rule, lambda x: x[1] ** 2), 1.0, 12)

    def test_product_polynomials_are_exact(self) -> None:
        """Products ``p(u'z) q(B'z)`` are exact at the stated degrees."""
        rng = random.Random(7)
        for n, line, deg in ((5, 4, 3), (4, 3, 5), (6, 2, 7), (3, 5, 5)):
            direction = random_direction(n, 10 + n)
            rule = directional_gaussian_rule(direction, line, deg)
            u = rule.direction
            for _ in range(3):
                c = [rng.uniform(-1.0, 1.0) for _ in range(n)]
                pc = [c[j] - dot(c, u) * u[j] for j in range(n)]
                spread2 = dot(pc, pc)
                r = rng.randrange(0, 2 * line)
                k = rng.randrange(0, deg + 1)

                def g(
                    x: Sequence[float],
                    r: int = r,
                    k: int = k,
                    c: list[float] = c,
                    u: Sequence[float] = u,
                ) -> float:
                    a = dot(x, u)
                    w = dot(x, c) - a * dot(c, u)
                    return a**r * w**k

                exact = (
                    0.0
                    if (r % 2 or k % 2)
                    else float(
                        odd_factorial(r) * odd_factorial(k) * spread2 ** (k // 2)
                    )
                )
                scale = max(abs(exact), 1.0)
                self.assertLess(abs(expectation(rule, g) - exact) / scale, 1e-12)

    def test_total_degree_polynomials_are_exact(self) -> None:
        """Every monomial up to the complement degree is exact."""
        for n, deg in ((4, 5), (3, 3), (5, 5)):
            rule = directional_gaussian_rule(random_direction(n, 40 + n), 3, deg)
            for exps in itertools.product(range(deg + 1), repeat=n):
                if sum(exps) > deg:
                    continue

                def g(x: Sequence[float], exps: tuple[int, ...] = exps) -> float:
                    return math.prod(xi**a for xi, a in zip(x, exps, strict=True))

                exact = monomial_moment(exps)
                self.assertLess(abs(expectation(rule, g) - exact), 1e-12, (n, exps))

    def test_not_exact_one_degree_above_along_the_line(self) -> None:
        """The moment of degree ``2 m`` along the line is not reproduced."""
        rule = directional_gaussian_rule(random_direction(4, 3), 3, 3)
        got = expectation(rule, lambda x: dot(x, rule.direction) ** 6)
        self.assertGreater(abs(got - 15.0) / 15.0, 0.1)

    def test_validation(self) -> None:
        """Invalid arguments raise ``ValueError``."""
        bad: list[tuple[object, ...]] = [
            ((0.0, 0.0), 3, 3),
            ((1.0,), 3, 3),
            ((1.0, float("nan")), 3, 3),
            ((1.0, 1.0), 0, 3),
            ((1.0, 1.0), True, 3),
            ((1.0, 1.0), 2.0, 3),
            ((1.0, 1.0), 101, 3),
            ((1.0, 1.0), 3, 4),
            ((1.0, 1.0), 3, True),
            ([1.0] * 22, 3, 7),
        ]
        for args in bad:
            with self.assertRaises(ValueError, msg=str(args)):
                directional_gaussian_rule(*args)  # type: ignore[arg-type]


class DirectionalTransformTests(unittest.TestCase):
    """Moments of ``directional_cubature_transform``."""

    mean = (0.5, -1.0, 2.0, 0.3)
    cov = (
        (2.0, 0.3, 0.1, 0.0),
        (0.3, 1.5, -0.2, 0.1),
        (0.1, -0.2, 1.0, 0.2),
        (0.0, 0.1, 0.2, 0.7),
    )
    grad = (1.0, -2.0, 0.5, 1.5)

    def test_linear_map(self) -> None:
        """A linear map gives ``A m``, ``A P A'`` and ``P A'``."""
        a = ((1.0, 2.0, 0.0, -1.0), (0.5, 0.0, 1.0, 1.0))
        b = (0.2, -0.4)

        def f(x: Sequence[float]) -> list[float]:
            return [dot(row, x) + off for row, off in zip(a, b, strict=True)]

        res = directional_cubature_transform(f, self.mean, self.cov, self.grad, 4, 3)
        self.assertEqual(res.points, 4 * 6)
        for i in range(2):
            want = dot(a[i], self.mean) + b[i]
            self.assertLess(abs(res.mean[i] - want), 1e-12)
            for j in range(2):
                pa = [dot(self.cov[k], a[j]) for k in range(4)]
                want_c = dot(a[i], pa)
                self.assertLess(abs(res.covariance[i][j] - want_c), 1e-12)
        for k in range(4):
            for j in range(2):
                want_x = dot(self.cov[k], a[j])
                self.assertLess(abs(res.cross_covariance[k][j] - want_x), 1e-12)

    def test_scaling_the_gradient_does_not_change_the_result(self) -> None:
        """Only the direction of the gradient matters."""

        def f(x: Sequence[float]) -> list[float]:
            return [math.sin(x[0]) + x[1] * x[2], math.exp(0.1 * x[3])]

        base = directional_cubature_transform(f, self.mean, self.cov, self.grad)
        for factor in (7.0, 1e-4):
            other = directional_cubature_transform(
                f, self.mean, self.cov, [factor * g for g in self.grad]
            )
            for x, y in zip(base.mean, other.mean, strict=True):
                self.assertLess(abs(x - y), 1e-12)
            for r1, r2 in zip(base.covariance, other.covariance, strict=True):
                for x, y in zip(r1, r2, strict=True):
                    self.assertLess(abs(x - y), 1e-12)

    def test_negated_gradient_gives_the_same_moments(self) -> None:
        """The line rule is symmetric, so the sign of the gradient is irrelevant."""

        def f(x: Sequence[float]) -> list[float]:
            return [math.sin(x[0]) + x[1] * x[2]]

        one = directional_cubature_transform(f, self.mean, self.cov, self.grad)
        two = directional_cubature_transform(
            f, self.mean, self.cov, [-g for g in self.grad]
        )
        self.assertLess(abs(one.mean[0] - two.mean[0]), 1e-12)

    def test_agrees_with_isotropic_rule_on_a_quadratic(self) -> None:
        """On a polynomial both rules are exact and agree."""

        def f(x: Sequence[float]) -> list[float]:
            return [x[0] ** 2 + x[1] * x[2] - x[3]]

        iso = positive_cubature_transform(f, self.mean, self.cov, 5)
        dirc = directional_cubature_transform(f, self.mean, self.cov, self.grad, 3, 5)
        self.assertLess(abs(iso.mean[0] - dirc.mean[0]), 1e-11)
        self.assertLess(abs(iso.covariance[0][0] - dirc.covariance[0][0]), 1e-9)

    def test_covariance_is_positive_semidefinite(self) -> None:
        """The propagated covariance has non-negative minors."""

        def f(x: Sequence[float]) -> list[float]:
            return [math.sin(3 * x[0]), math.cos(2 * x[1]) * x[2], x[3] ** 2]

        res = directional_cubature_transform(f, self.mean, self.cov, self.grad, 9, 3)
        c = res.covariance
        self.assertGreaterEqual(c[0][0], 0.0)
        self.assertGreaterEqual(c[0][0] * c[1][1] - c[0][1] ** 2, -1e-14)
        det = (
            c[0][0] * (c[1][1] * c[2][2] - c[1][2] ** 2)
            - c[0][1] * (c[0][1] * c[2][2] - c[1][2] * c[0][2])
            + c[0][2] * (c[0][1] * c[1][2] - c[1][1] * c[0][2])
        )
        self.assertGreaterEqual(det, -1e-14)

    def test_two_line_points_reproduce_a_linear_map_exactly(self) -> None:
        """With m = 2 the identity map returns the input mean and covariance."""
        r = directional_cubature_transform(
            lambda x: list(x), self.mean, self.cov, self.grad, line_points=2
        )
        for i, row in enumerate(self.cov):
            self.assertAlmostEqual(r.mean[i], self.mean[i], delta=1e-13)
            for j, value in enumerate(row):
                self.assertAlmostEqual(r.covariance[i][j], value, delta=1e-13)

    def test_validation(self) -> None:
        """Invalid arguments raise ``ValueError``."""

        def f(x: Sequence[float]) -> list[float]:
            return [x[0]]

        m, p, g = self.mean, self.cov, self.grad
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, p, (0.0, 0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, p, g[:3])
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, p, (1.0, 2.0, float("inf"), 0.0))
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, p, g, line_points=0)
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, p, g, line_points=True)
        # One Gauss-Hermite point along u is the node 0: no variance along u,
        # so the image covariance of even the identity map would be wrong.
        with self.assertRaisesRegex(ValueError, "at least 2"):
            directional_cubature_transform(f, m, p, g, line_points=1)
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, p, g, complement_degree=4)
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, m, [row[:3] for row in p], g)
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, (1.0,), ((1.0,),), (1.0,))
        # A gradient in the null space of the covariance has no whitened part.
        singular = ((1.0, 0.0), (0.0, 0.0))
        with self.assertRaises(ValueError):
            directional_cubature_transform(f, (0.0, 0.0), singular, (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
