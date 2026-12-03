"""Tests for correlated input posteriors propagated through a model.

No roadmap fixture exists for this propagation, so no identifier starts with
``FX-``. The oracles are closed forms recomputed in the test (the moments of
a product of correlated normal variables by Isserlis' formula, the lognormal
moments of an exponential of a linear form, the law of propagation with
correlation of :func:`probstat.uq.propagate_gum`, the closed-form covariance
of a straight-line fit), exactness of the Gauss-Hermite rule on monomials,
the independent product rule written in the test, and seeded sampling
compared within Monte Carlo standard errors. A simulation is never an
expected value.

References:
    [EQ-MEAS-GUM-074], [EQ-MEAS-GUM-075], [EQ-MEAS-GUM-076],
    [EQ-MEAS-GUM-003].

"""

from __future__ import annotations

import math
import random
import unittest

from probstat.uq import (
    gauss_hermite_rule,
    gaussian_joint_posterior,
    joint_posterior_from_samples,
    propagate_correlated_quadrature,
    propagate_correlated_sampling,
    propagate_gum,
    propagate_joint_samples,
    straight_line_posterior,
)


def double_factorial(n: int) -> int:
    """Return ``n!!`` for odd ``n`` (and 1 for ``n = -1``).

    Args:
        n: Odd integer, at least -1.

    Returns:
        The product ``n (n - 2) ... 1``.

    References:
        [EQ-MEAS-GUM-074]. No mathematical equation is evaluated.

    """
    out = 1
    while n > 1:
        out *= n
        n -= 2
    return out


class GaussHermiteTests(unittest.TestCase):
    """The one-dimensional rule for the standard normal weight."""

    def test_small_orders_have_known_nodes(self) -> None:
        """Orders 2 and 3: nodes ``+-1``; ``0, +-sqrt(3)`` with weights 2/3, 1/6."""
        nodes, weights = gauss_hermite_rule(2)
        self.assertAlmostEqual(nodes[0], -1.0, delta=1e-14)
        self.assertAlmostEqual(nodes[1], 1.0, delta=1e-14)
        self.assertAlmostEqual(weights[0], 0.5, delta=1e-14)
        nodes, weights = gauss_hermite_rule(3)
        self.assertAlmostEqual(nodes[2], math.sqrt(3.0), delta=1e-14)
        self.assertAlmostEqual(nodes[1], 0.0, delta=1e-14)
        self.assertAlmostEqual(weights[1], 2.0 / 3.0, delta=1e-14)
        self.assertAlmostEqual(weights[0], 1.0 / 6.0, delta=1e-14)

    def test_monomials_are_exact_up_to_degree_two_n_minus_one(self) -> None:
        """``E z^(2k) = (2k - 1)!!`` for ``k < n``, odd moments vanish."""
        for order in (4, 9, 12, 24, 40):
            nodes, weights = gauss_hermite_rule(order)
            self.assertTrue(all(w > 0.0 for w in weights))
            self.assertAlmostEqual(math.fsum(weights), 1.0, delta=1e-14)
            for k in range(min(order, 8)):
                exact = double_factorial(2 * k - 1)
                got = math.fsum(
                    w * x ** (2 * k) for x, w in zip(nodes, weights, strict=True)
                )
                self.assertLessEqual(
                    abs(got - exact), 1e-12 * exact, msg=f"{order} {k}"
                )
                odd = math.fsum(
                    w * x ** (2 * k + 1) for x, w in zip(nodes, weights, strict=True)
                )
                self.assertLessEqual(abs(odd), 1e-12 * (exact + 1.0))
        with self.assertRaises(ValueError):
            gauss_hermite_rule(0)
        with self.assertRaises(ValueError):
            gauss_hermite_rule(41)


class JointPosteriorTests(unittest.TestCase):
    """Construction and validation of the Gaussian joint posterior."""

    def test_covariance_from_uncertainties_and_correlation(self) -> None:
        """``S_ij = r_ij u_i u_j`` and the factor reproduces it."""
        joint = gaussian_joint_posterior(
            [1.0, 2.0, 3.0],
            uncertainties=[0.5, 0.2, 1.5],
            correlation=[[1, 0.6, -0.3], [0.6, 1, 0.1], [-0.3, 0.1, 1]],
        )
        self.assertEqual(joint.dimension, 3)
        self.assertAlmostEqual(joint.covariance[0][1], 0.6 * 0.5 * 0.2, delta=1e-15)
        self.assertAlmostEqual(joint.covariance[2][0], -0.3 * 1.5 * 0.5, delta=1e-15)
        self.assertEqual(joint.standard_uncertainties, (0.5, 0.2, 1.5))
        self.assertAlmostEqual(joint.correlation[0][2], -0.3, delta=1e-15)
        for i in range(3):
            for j in range(3):
                llt = math.fsum(
                    joint.factor[i][k] * joint.factor[j][k] for k in range(3)
                )
                self.assertAlmostEqual(llt, joint.covariance[i][j], delta=1e-14)

    def test_exact_common_reference_is_accepted(self) -> None:
        """Correlation one gives a singular covariance, which is allowed."""
        joint = gaussian_joint_posterior(
            [0.0, 1.0], uncertainties=[1.0, 2.0], correlation=[[1, 1], [1, 1]]
        )
        out = propagate_correlated_quadrature(lambda a, b: b - 2.0 * a, joint)
        self.assertAlmostEqual(out.standard_deviation, 0.0, delta=1e-12)

    def test_invalid_inputs(self) -> None:
        """Asymmetric, indefinite, over-determined and wrongly shaped input."""
        with self.assertRaises(ValueError):
            gaussian_joint_posterior([0, 0], [[1.0, 0.5], [0.0, 1.0]])
        with self.assertRaises(ValueError):
            gaussian_joint_posterior([0, 0], [[1.0, 2.0], [2.0, 1.0]])
        with self.assertRaises(ValueError):
            gaussian_joint_posterior(
                [0, 0], uncertainties=[1, 1], correlation=[[1, 1.2], [1.2, 1]]
            )
        with self.assertRaises(ValueError):
            gaussian_joint_posterior([0, 0], [[1, 0], [0, 1]], uncertainties=[1, 1])
        with self.assertRaises(ValueError):
            gaussian_joint_posterior([0, 0])
        with self.assertRaises(ValueError):
            gaussian_joint_posterior([0, 0], [[1.0]])
        joint = gaussian_joint_posterior([0.0] * 4, uncertainties=[1.0] * 4)
        with self.assertRaises(ValueError):
            propagate_correlated_quadrature(lambda *x: sum(x), joint)
        small = gaussian_joint_posterior([0.0], uncertainties=[1.0])
        with self.assertRaises(ValueError):
            propagate_correlated_quadrature(lambda a: a, small, order=1)
        with self.assertRaises(ValueError):
            propagate_correlated_sampling(lambda a: a, small, 100, 1)
        with self.assertRaises(ValueError):
            propagate_correlated_quadrature(lambda a: math.inf, small)


class QuadratureTests(unittest.TestCase):
    """The tensor quadrature against closed forms."""

    def test_product_of_two_correlated_inputs(self) -> None:
        """Isserlis: mean ``m1 m2 + c``, variance with the correlation terms."""
        m1, m2, s1, s2 = 2.0, 3.0, 0.5, 0.2
        for rho in (-0.9, -0.3, 0.0, 0.4, 0.95):
            joint = gaussian_joint_posterior(
                [m1, m2], uncertainties=[s1, s2], correlation=[[1, rho], [rho, 1]]
            )
            out = propagate_correlated_quadrature(lambda a, b: a * b, joint, order=6)
            c = rho * s1 * s2
            var = (
                m1**2 * s2**2 + m2**2 * s1**2 + 2.0 * m1 * m2 * c + s1**2 * s2**2 + c**2
            )
            self.assertLessEqual(
                abs(out.mean - (m1 * m2 + c)), 1e-12 * 6.0, msg=str(rho)
            )
            self.assertLessEqual(
                abs(out.standard_deviation**2 - var), 1e-12 * var, msg=str(rho)
            )
            self.assertEqual(out.evaluations, 36)

    def test_zero_correlation_is_the_independent_product_rule(self) -> None:
        """With ``r = 0`` the sum is the product of the one-dimensional rules."""
        joint = gaussian_joint_posterior([1.0, 2.0], uncertainties=[0.3, 0.4])

        def model(a: float, b: float) -> float:
            """Return a smooth nonlinear function of two inputs.

            Args:
                a: First input.
                b: Second input.

            Returns:
                ``exp(a / 3) cos(b / 2)``.

            References:
                [EQ-MEAS-GUM-074]. No mathematical equation is evaluated.

            """
            return math.exp(a / 3.0) * math.cos(b / 2.0)

        out = propagate_correlated_quadrature(model, joint, order=10)
        nodes, weights = gauss_hermite_rule(10)
        mean = math.fsum(
            wi * wj * model(1.0 + 0.3 * zi, 2.0 + 0.4 * zj)
            for zi, wi in zip(nodes, weights, strict=True)
            for zj, wj in zip(nodes, weights, strict=True)
        )
        second = math.fsum(
            wi * wj * model(1.0 + 0.3 * zi, 2.0 + 0.4 * zj) ** 2
            for zi, wi in zip(nodes, weights, strict=True)
            for zj, wj in zip(nodes, weights, strict=True)
        )
        self.assertLessEqual(abs(out.mean - mean), 1e-12 * abs(mean))
        self.assertLessEqual(
            abs(out.standard_deviation - math.sqrt(second - mean * mean)), 1e-12
        )
        # closed form: E exp(a X) cos(b Y) with independent normals
        a, b = 1.0 / 3.0, 0.5
        exact = (
            math.exp(a * 1.0 + 0.5 * (a * 0.3) ** 2)
            * math.exp(-0.5 * (b * 0.4) ** 2)
            * math.cos(b * 2.0)
        )
        self.assertLessEqual(abs(out.mean - exact), 1e-12 * exact)

    def test_exponential_of_a_linear_form_is_lognormal(self) -> None:
        """Three correlated inputs: ``exp(a' x)`` has lognormal moments."""
        corr = [[1, 0.5, -0.4], [0.5, 1, 0.2], [-0.4, 0.2, 1]]
        means = [1.0, 2.0, 0.5]
        u = [0.8, 0.5, 1.1]
        joint = gaussian_joint_posterior(means, uncertainties=u, correlation=corr)
        a = [0.1, -0.2, 0.15]
        out = propagate_correlated_quadrature(
            lambda x, y, z: math.exp(a[0] * x + a[1] * y + a[2] * z), joint, order=14
        )
        var_lin = sum(
            a[i] * a[j] * corr[i][j] * u[i] * u[j] for i in range(3) for j in range(3)
        )
        mu_lin = sum(ai * mi for ai, mi in zip(a, means, strict=True))
        mean = math.exp(mu_lin + 0.5 * var_lin)
        sd = mean * math.sqrt(math.expm1(var_lin))
        skew = (math.exp(var_lin) + 2.0) * math.sqrt(math.expm1(var_lin))
        self.assertEqual(out.evaluations, 14**3)
        self.assertLessEqual(abs(out.mean - mean), 1e-12 * mean)
        self.assertLessEqual(abs(out.standard_deviation - sd), 1e-11 * sd)
        self.assertLessEqual(abs(out.skewness - skew), 1e-9 * skew)

    def test_linear_model_equals_the_law_of_propagation_with_correlation(self) -> None:
        """A linear model gives ``f(m)`` and ``c' S c`` like ``propagate_gum``."""
        corr = [[1, 0.7, -0.2], [0.7, 1, 0.5], [-0.2, 0.5, 1]]
        means = [4.0, -1.0, 2.0]
        u = [0.3, 0.6, 0.1]
        coef = [2.0, -3.0, 0.5]
        joint = gaussian_joint_posterior(means, uncertainties=u, correlation=corr)
        out = propagate_correlated_quadrature(
            lambda x, y, z: 1.0 + coef[0] * x + coef[1] * y + coef[2] * z,
            joint,
            order=3,
        )
        var = sum(
            coef[i] * coef[j] * corr[i][j] * u[i] * u[j]
            for i in range(3)
            for j in range(3)
        )
        mean = 1.0 + sum(c * m for c, m in zip(coef, means, strict=True))
        self.assertLessEqual(abs(out.mean - mean), 1e-12 * abs(mean))
        self.assertLessEqual(abs(out.standard_deviation**2 - var), 1e-12 * var)
        gum = propagate_gum(
            lambda v: 1.0 + coef[0] * v[0] + coef[1] * v[1] + coef[2] * v[2],
            means,
            joint.covariance,
        )
        self.assertLessEqual(abs(out.standard_deviation - gum.u), 1e-12 * gum.u)
        self.assertLessEqual(abs(out.mean - gum.estimate[0]), 1e-12 * abs(mean))
        self.assertAlmostEqual(out.skewness, 0.0, delta=1e-9)

    def test_correlation_changes_the_difference_of_two_inputs(self) -> None:
        """``x1 - x2`` has variance ``u1^2 + u2^2 - 2 r u1 u2``."""
        for rho in (0.0, 0.8, -0.8):
            joint = gaussian_joint_posterior(
                [5.0, 4.0], uncertainties=[1.0, 0.5], correlation=[[1, rho], [rho, 1]]
            )
            out = propagate_correlated_quadrature(lambda a, b: a - b, joint, order=2)
            self.assertAlmostEqual(
                out.standard_deviation**2, 1.0 + 0.25 - 2.0 * rho * 0.5, delta=1e-13
            )


class SamplingTests(unittest.TestCase):
    """Sampling of the joint posterior and of given joint draws."""

    def test_sampling_agrees_with_quadrature_within_four_standard_errors(self) -> None:
        """A nonlinear model of three correlated inputs, 60000 seeded draws."""
        corr = [[1, 0.6, -0.4], [0.6, 1, 0.2], [-0.4, 0.2, 1]]
        joint = gaussian_joint_posterior(
            [10.0, 2.0, 1.0], uncertainties=[0.6, 0.3, 0.2], correlation=corr
        )

        def model(a: float, b: float, c: float) -> float:
            """Return a nonlinear function of three inputs.

            Args:
                a: First input.
                b: Second input.
                c: Third input.

            Returns:
                ``a b / (1 + c^2) + exp(c)``.

            References:
                [EQ-MEAS-GUM-074]. No mathematical equation is evaluated.

            """
            return a * b / (1.0 + c * c) + math.exp(c)

        quad = propagate_correlated_quadrature(model, joint, order=16)
        samp = propagate_correlated_sampling(model, joint, 60000, 4)
        self.assertEqual(samp.size, 60000)
        self.assertLess(abs(samp.mean - quad.mean), 4.0 * samp.mean_mcse)
        self.assertLess(
            abs(samp.standard_deviation - quad.standard_deviation), 4.0 * samp.sd_mcse
        )
        low, high = samp.interval
        self.assertLess(low, quad.mean)
        self.assertGreater(high, quad.mean)
        again = propagate_correlated_sampling(model, joint, 60000, 4)
        self.assertEqual(samp, again)

    def test_joint_draws_are_summarized_directly(self) -> None:
        """Moment matching and propagation of given rows equal direct sums."""
        rng = random.Random(21)
        rows = []
        for _ in range(3000):
            z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
            rows.append(
                [5.0 + 0.4 * z1, 1.0 + 0.1 * (0.7 * z1 + math.sqrt(1 - 0.49) * z2)]
            )
        joint = joint_posterior_from_samples(rows)
        n = len(rows)
        m1 = math.fsum(r[0] for r in rows) / n
        m2 = math.fsum(r[1] for r in rows) / n
        c12 = math.fsum((r[0] - m1) * (r[1] - m2) for r in rows) / (n - 1)
        self.assertEqual(joint.means, (m1, m2))
        self.assertLessEqual(abs(joint.covariance[0][1] - c12), 1e-15)
        self.assertAlmostEqual(joint.correlation[0][1], 0.7, delta=0.04)
        out = propagate_joint_samples(lambda a, b: a / b, rows)
        ys = [r[0] / r[1] for r in rows]
        mean = math.fsum(ys) / n
        sd = math.sqrt(math.fsum((y - mean) ** 2 for y in ys) / (n - 1))
        self.assertLessEqual(abs(out.mean - mean), 1e-13 * mean)
        self.assertLessEqual(abs(out.standard_deviation - sd), 1e-13 * sd)
        quad = propagate_correlated_quadrature(lambda a, b: a / b, joint, order=20)
        self.assertLess(abs(out.mean - quad.mean), 4.0 * out.mean_mcse)
        with self.assertRaises(ValueError):
            propagate_joint_samples(lambda a, b: a, rows[:10])
        with self.assertRaises(ValueError):
            joint_posterior_from_samples(rows[:2])


class StraightLineTests(unittest.TestCase):
    """The posterior of a straight-line calibration shared by two inputs."""

    X = (1.0, 2.0, 3.0, 4.0, 5.0, 6.0)
    Y = (2.1, 3.9, 6.2, 7.8, 10.1, 12.3)

    def test_covariance_is_the_inverse_normal_matrix(self) -> None:
        """Known sigma: ``sigma^2 (X'X)^-1`` from the explicit 2 by 2 inverse."""
        sigma = 0.25
        joint = straight_line_posterior(self.X, self.Y, sigma)
        n = len(self.X)
        sx = sum(self.X)
        sxx = sum(x * x for x in self.X)
        det = n * sxx - sx * sx
        inverse = [[sxx / det, -sx / det], [-sx / det, n / det]]
        for i in range(2):
            for j in range(2):
                exact = sigma**2 * inverse[i][j]
                self.assertLessEqual(
                    abs(joint.covariance[i][j] - exact), 1e-13 * abs(exact) + 1e-18
                )
        # normal equations: (X'X) beta = X'y
        sy = sum(self.Y)
        sxy = sum(x * y for x, y in zip(self.X, self.Y, strict=True))
        a = (sxx * sy - sx * sxy) / det
        b = (n * sxy - sx * sy) / det
        self.assertLessEqual(abs(joint.means[0] - a), 1e-13)
        self.assertLessEqual(abs(joint.means[1] - b), 1e-13)

    def test_unknown_sigma_uses_the_residual_variance(self) -> None:
        """Plug-in ``s^2 = RSS / (n - 2)``."""
        joint = straight_line_posterior(self.X, self.Y)
        a, b = joint.means
        rss = sum((y - a - b * x) ** 2 for x, y in zip(self.X, self.Y, strict=True))
        known = straight_line_posterior(self.X, self.Y, math.sqrt(rss / 4.0))
        self.assertLessEqual(
            abs(joint.covariance[0][1] - known.covariance[0][1]), 1e-15
        )
        self.assertLessEqual(
            abs(joint.covariance[1][1] - known.covariance[1][1]), 1e-15
        )
        with self.assertRaises(ValueError):
            straight_line_posterior([1.0, 2.0], [1.0, 2.0])
        with self.assertRaises(ValueError):
            straight_line_posterior([1.0, 1.0, 1.0], [1.0, 2.0, 3.0], 1.0)
        with self.assertRaises(ValueError):
            straight_line_posterior(self.X, self.Y, -1.0)

    def test_prediction_and_inverse_prediction_through_the_shared_fit(self) -> None:
        """``a + b x0`` has the textbook variance; ``(y0 - a) / b`` by two routes."""
        sigma = 0.25
        joint = straight_line_posterior(self.X, self.Y, sigma)
        n = len(self.X)
        xbar = sum(self.X) / n
        sxx = sum((x - xbar) ** 2 for x in self.X)
        x0 = 7.5
        pred = propagate_correlated_quadrature(lambda a, b: a + b * x0, joint, order=3)
        var = sigma**2 * (1.0 / n + (x0 - xbar) ** 2 / sxx)
        self.assertLessEqual(abs(pred.standard_deviation**2 - var), 1e-12 * var)
        ignoring = joint.covariance[0][0] + x0**2 * joint.covariance[1][1]
        self.assertNotAlmostEqual(pred.standard_deviation**2, ignoring, delta=1e-4)
        y0 = 9.0

        def inverse(a: float, b: float) -> float:
            """Return the abscissa at which the fitted line equals ``y0``.

            Args:
                a: Intercept.
                b: Slope.

            Returns:
                ``(y0 - a) / b``.

            References:
                [EQ-MEAS-GUM-076]. No mathematical equation is evaluated.

            """
            return (y0 - a) / b

        quad = propagate_correlated_quadrature(inverse, joint, order=20)
        samp = propagate_correlated_sampling(inverse, joint, 40000, 17)
        self.assertLess(abs(samp.mean - quad.mean), 4.0 * samp.mean_mcse)
        self.assertLess(
            abs(samp.standard_deviation - quad.standard_deviation), 4.0 * samp.sd_mcse
        )
        # the first-order value of the shared calibration
        a, b = joint.means
        first = propagate_gum(lambda v: (y0 - v[0]) / v[1], [a, b], joint.covariance)
        self.assertLess(abs(first.u - quad.standard_deviation) / first.u, 0.01)


if __name__ == "__main__":
    unittest.main()
