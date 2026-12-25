"""Tests for regression partial EVPI, nested Monte Carlo EVSI and retesting.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name where one exists; analytic values are compared at relative
1e-12 (or the stated tolerance) with the formula recomputed here, stored
values within half a unit of their last digit. Simulations are independent
checks within four standard errors, with a fixed seed, never expected values.

References:
    [REF-HOWARD-1966], [REF-ADES-LU-CLAXTON-2004],
    [REF-STRONG-OAKLEY-BRENNAN-2014], [REF-RAINFORTH-ETAL-2018].

"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.engineering.risk import (
    ThreeActionSpec,
    nested_evsi_bias_study,
    nested_evsi_expectation,
    nested_monte_carlo_evsi,
    normal_value_of_information,
    regression_partial_evpi,
    three_action_decision,
    three_action_regions,
)

N01 = NormalDist()


def half_unit(text: str) -> float:
    """Return half a unit of the last digit of a stored decimal.

    Args:
        text: The stored value as written in the fixture.

    Returns:
        Half a unit in the last place.

    References:
        [REF-HOWARD-1966]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def normal_positive_part(mean: float, sd: float) -> float:
    """Return ``E max(Y, 0)`` for ``Y ~ N(mean, sd^2)`` from the formula.

    Args:
        mean: Mean.
        sd: Positive standard deviation.

    Returns:
        ``mean Phi(mean/sd) + sd phi(mean/sd)``.

    References:
        [REF-HOWARD-1966]. No mathematical equation of the registry beyond
        EQ-MEAS-VOI-001 is evaluated.

    """
    z = mean / sd
    return mean * N01.cdf(z) + sd * math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def simpson(f: object, a: float, b: float, n: int) -> float:
    """Integrate ``f`` on ``[a, b]`` by the composite Simpson rule.

    Args:
        f: Callable of one float.
        a: Lower limit.
        b: Upper limit.
        n: Even number of intervals.

    Returns:
        The integral estimate.

    References:
        [REF-HOWARD-1966]. No mathematical equation of the registry is
        evaluated.

    """
    assert callable(f)
    h = (b - a) / n
    total = f(a) + f(b)
    for i in range(1, n):
        total += (4 if i % 2 else 2) * f(a + i * h)
    return float(total * h / 3.0)


class RegressionEvpiTests(unittest.TestCase):
    """Regression-based partial EVPI."""

    def sample(self, seed: int, size: int = 1500) -> tuple[list[float], list[float]]:
        """Return ``phi ~ N(0.3, 1)`` and an independent ``psi ~ N(0, 1)``.

        Args:
            seed: Generator seed.
            size: Sample size.

        Returns:
            The two samples.

        References:
            [REF-STRONG-OAKLEY-BRENNAN-2014]. No mathematical equation is
            evaluated.

        """
        rng = random.Random(seed)
        phi = [rng.gauss(0.3, 1.0) for _ in range(size)]
        psi = [rng.gauss(0.0, 1.0) for _ in range(size)]
        return phi, psi

    def test_fx_14_evpi_evsi_normal_closed_form_recomputed(self) -> None:
        """FX-14-EVPI-EVSI: accept q = phi + psi, psi independent noise."""
        truth = normal_positive_part(0.3, 1.0) - 0.3
        self.assertLess(abs(truth - 0.2667612421), half_unit("0.2667612421"))
        phi, psi = self.sample(1)
        result = regression_partial_evpi(
            phi,
            [[a + b for a, b in zip(phi, psi, strict=True)], [0.0] * len(phi)],
            bootstrap=100,
            seed=3,
        )
        self.assertEqual(result.degree, 1)
        self.assertTrue(result.degree_selected)
        self.assertGreater(result.standard_error, 0.0)
        self.assertLess(abs(result.evpi - truth), 4.0 * result.standard_error)
        self.assertGreaterEqual(result.evpi, 0.0)
        self.assertEqual(result.best_decision_now, 0)
        self.assertEqual(len(result.r_squared), 2)

    def test_exact_linear_conditional_mean_equals_sample_statistic(self) -> None:
        """With NB = phi the degree-1 fit is exact and no error is added."""
        phi, _ = self.sample(2)
        result = regression_partial_evpi(
            phi, [phi, [0.0] * len(phi)], degree=1, bootstrap=0
        )
        direct = math.fsum(max(x, 0.0) for x in phi) / len(phi) - max(
            math.fsum(phi) / len(phi), 0.0
        )
        self.assertAlmostEqual(result.evpi / direct, 1.0, delta=1e-12)
        self.assertTrue(math.isnan(result.standard_error))

    def test_cubic_needs_degree_three(self) -> None:
        """A cubic conditional mean: degree 1 is biased, the choice is 3."""

        def truth() -> float:
            """Return ``E max(g, 0) - max(E g, 0)`` for the cubic by Simpson.

            References:
                [REF-STRONG-OAKLEY-BRENNAN-2014].

            """

            def f(x: float) -> float:
                """Return the weighted positive part of the cubic.

                References:
                    [REF-STRONG-OAKLEY-BRENNAN-2014].

                """
                return (
                    max(x**3 - 0.5 * x + 0.2, 0.0)
                    * math.exp(-0.5 * x * x)
                    / math.sqrt(2.0 * math.pi)
                )

            return simpson(f, -9.0, 9.0, 40000) - 0.2

        rng = random.Random(5)
        size = 1500
        phi = [rng.gauss(0.0, 1.0) for _ in range(size)]
        psi = [rng.gauss(0.0, 1.0) for _ in range(size)]
        nb = [[x**3 - 0.5 * x + 0.2 + p for x, p in zip(phi, psi, strict=True)]]
        nb.append([0.0] * size)
        exact = truth()
        chosen = regression_partial_evpi(phi, nb, bootstrap=100, seed=1)
        self.assertEqual(chosen.degree, 3)
        self.assertLess(abs(chosen.evpi - exact), 4.0 * chosen.standard_error)
        linear = regression_partial_evpi(phi, nb, degree=1, bootstrap=0)
        self.assertGreater(abs(linear.evpi - exact), 0.2)
        self.assertEqual([p for p, _ in chosen.press_by_degree], list(range(7)))

    def test_parameter_without_influence_has_no_partial_value(self) -> None:
        """If the net benefit does not depend on phi the estimate is zero."""
        phi, psi = self.sample(4)
        result = regression_partial_evpi(
            phi, [[0.3 + p for p in psi], [0.0] * len(phi)], bootstrap=20, seed=2
        )
        self.assertLess(result.evpi, 5e-3)
        self.assertGreaterEqual(result.evpi, 0.0)

    def test_same_seed_same_standard_error(self) -> None:
        """The bootstrap is seeded."""
        phi, psi = self.sample(6, 300)
        nb = [[a + b for a, b in zip(phi, psi, strict=True)], [0.0] * 300]
        one = regression_partial_evpi(phi, nb, bootstrap=10, seed=9)
        two = regression_partial_evpi(phi, nb, bootstrap=10, seed=9)
        self.assertEqual(one.standard_error, two.standard_error)

    def test_invalid_inputs(self) -> None:
        """Too few points, one decision, ragged rows and constant phi."""
        phi, psi = self.sample(7, 50)
        good = [[a + b for a, b in zip(phi, psi, strict=True)], [0.0] * 50]
        with self.assertRaises(ValueError):
            regression_partial_evpi(phi[:5], [r[:5] for r in good], degree=3)
        with self.assertRaises(ValueError):
            regression_partial_evpi(phi, good[:1])
        with self.assertRaises(ValueError):
            regression_partial_evpi(phi, [good[0], [0.0] * 49])
        with self.assertRaises(ValueError):
            regression_partial_evpi([1.0] * 50, good)
        with self.assertRaises(ValueError):
            regression_partial_evpi(phi, good, degree=-1)
        with self.assertRaises(ValueError):
            regression_partial_evpi(phi, good, press_tolerance=-1.0)


class NestedEvsiTests(unittest.TestCase):
    """Nested Monte Carlo EVSI and its bias as the inner sample grows."""

    def test_fx_14_evpi_evsi_exact_values(self) -> None:
        """FX-14-EVPI-EVSI: EVSI 0.1974780654; one inner draw gives EVPI."""
        exact = normal_value_of_information(0.3, 1.0, 0.5)
        one = nested_evsi_expectation(0.3, 1.0, 0.5, 1)
        self.assertLess(abs(one.evsi - 0.1974780654), half_unit("0.1974780654"))
        self.assertAlmostEqual(one.evsi / exact.evsi, 1.0, delta=1e-12)
        # With one posterior draw the inner mean is a draw of theta itself.
        self.assertLess(abs(exact.evpi - 0.2667612421), half_unit("0.2667612421"))
        self.assertAlmostEqual(one.expected_upper / exact.evpi, 1.0, delta=1e-12)

    def test_bias_brackets_the_truth_and_decays_like_one_over_m(self) -> None:
        """Upper bias positive, policy bias negative, both of order 1 / M."""
        previous_up, previous_down = math.inf, math.inf
        for m in (1, 2, 4, 8, 16, 32, 64, 128, 256):
            e = nested_evsi_expectation(0.3, 1.0, 0.5, m)
            self.assertGreater(e.bias_upper, 0.0)
            self.assertLess(e.bias_policy, 0.0)
            self.assertLess(e.bias_upper, previous_up)
            self.assertLess(-e.bias_policy, previous_down)
            previous_up, previous_down = e.bias_upper, -e.bias_policy
        m = 1_000_000
        e = nested_evsi_expectation(0.3, 1.0, 0.5, m)
        tau = 1.0 / math.sqrt(1.5)
        s2 = 0.5 / 1.5
        slope = (
            (s2 / (2.0 * tau))
            * math.exp(-0.5 * (0.3 / tau) ** 2)
            / math.sqrt(2.0 * math.pi)
        )
        self.assertAlmostEqual(e.bias_upper * m / slope, 1.0, delta=1e-4)
        self.assertAlmostEqual(e.bias_policy * m / slope, -1.0, delta=1e-4)

    def test_simulated_bias_matches_the_closed_form(self) -> None:
        """Simulated bias at M = 1, 4, 16 within four standard errors."""
        rows = nested_evsi_bias_study(
            0.3,
            1.0,
            0.5,
            inner_sizes=(1, 4, 16),
            outer=2000,
            replications=6,
            seed=11,
        )
        for row in rows:
            self.assertLess(abs(row.z_upper), 4.0, msg=f"M={row.inner}")
            self.assertLess(abs(row.z_policy), 4.0, msg=f"M={row.inner}")
            lower = row.mean_policy - 4.0 * row.mcse_policy
            upper = row.mean_upper + 4.0 * row.mcse_upper
            self.assertTrue(lower <= row.expectation.evsi <= upper)
        first, last = rows[0], rows[-1]
        self.assertGreater(first.bias_upper, 5.0 * first.mcse_upper)
        self.assertLess(first.bias_policy, -5.0 * first.mcse_policy)
        self.assertLess(abs(last.bias_upper), abs(first.bias_upper))
        self.assertLess(abs(last.bias_policy), abs(first.bias_policy))

    def test_estimator_is_seeded_and_validates(self) -> None:
        """Same seed same value; bad sizes and variances are refused."""

        def accept(theta: float) -> float:
            """Return the accept value ``theta``.

            References:
                [EQ-MEAS-VOI-008].

            """
            return theta

        a = nested_monte_carlo_evsi(0.3, 1.0, 0.5, accept, outer=200, inner=3, seed=5)
        b = nested_monte_carlo_evsi(0.3, 1.0, 0.5, accept, outer=200, inner=3, seed=5)
        self.assertEqual(a.evsi_upper, b.evsi_upper)
        self.assertGreater(a.standard_error_upper, 0.0)
        with self.assertRaises(ValueError):
            nested_monte_carlo_evsi(0.3, 1.0, 0.5, accept, outer=0, inner=3, seed=5)
        with self.assertRaises(ValueError):
            nested_monte_carlo_evsi(0.3, 0.0, 0.5, accept, outer=10, inner=3, seed=5)
        with self.assertRaises(ValueError):
            nested_evsi_expectation(0.3, 1.0, 0.5, 0)
        with self.assertRaises(ValueError):
            nested_evsi_bias_study(
                0.3, 1.0, 0.5, inner_sizes=(1,), outer=10, replications=1, seed=1
            )


def brute_force_terminal(mean: float, sd: float, spec: ThreeActionSpec) -> float:
    """Return the terminal loss after a retest by a fine Simpson rule.

    Args:
        mean: Posterior mean.
        sd: Posterior standard deviation.
        spec: Specification with a finite positive retest variance.

    Returns:
        ``E min(k_a p', k_r (1 - p'))`` over the preposterior law.

    References:
        [EQ-MEAS-VOI-009].

    """
    r = spec.retest_noise_variance
    post_sd = math.sqrt(sd * sd * r / (sd * sd + r))
    spread = math.sqrt(sd * sd - post_sd * post_sd)
    sign = 1.0 if spec.side == "upper" else -1.0

    def f(w: float) -> float:
        """Return the weighted terminal loss at standardized ``w``.

        References:
            [EQ-MEAS-VOI-009].

        """
        m_new = mean + spread * w
        p = N01.cdf(sign * (m_new - spec.specification_limit) / post_sd)
        loss = min(spec.false_accept_loss * p, spec.false_reject_loss * (1.0 - p))
        return loss * math.exp(-0.5 * w * w) / math.sqrt(2.0 * math.pi)

    return simpson(f, -10.0, 10.0, 40000)


class ThreeActionTests(unittest.TestCase):
    """Accept, reject or retest for a normal measurement."""

    def test_fx_14_specific_risk_in_the_decision(self) -> None:
        """FX-14-SPECIFIC-RISK: mean 505, sd 5, lower limit 500 gives 0.158655."""
        spec = ThreeActionSpec(500.0, 10.0, 2.0, 0.5, math.inf, side="lower")
        d = three_action_decision(505.0, 5.0, spec)
        self.assertLess(
            abs(d.nonconformity_probability - 0.158655), half_unit("0.158655")
        )
        self.assertAlmostEqual(d.nonconformity_probability, N01.cdf(-1.0), delta=1e-12)
        self.assertAlmostEqual(d.loss_accept, 10.0 * N01.cdf(-1.0), delta=1e-12)
        self.assertAlmostEqual(d.loss_reject, 2.0 * N01.cdf(1.0), delta=1e-12)
        self.assertEqual(d.action, "accept")
        self.assertAlmostEqual(d.retest_information_value, 0.0, delta=1e-12)
        self.assertAlmostEqual(d.retest_net_value, -0.5, delta=1e-12)

    def test_perfect_retest_regions_in_closed_form(self) -> None:
        """A perfect retest costing c is worth it between two normal quantiles."""
        spec = ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.0)
        s = 0.3
        regions = three_action_regions(s, spec).regions
        self.assertEqual([r.action for r in regions], ["accept", "retest", "reject"])
        accept_end = 10.0 + s * N01.inv_cdf(0.05 / 10.0)
        reject_start = 10.0 - s * N01.inv_cdf(0.05 / 2.0)
        self.assertAlmostEqual(regions[0].upper / accept_end, 1.0, delta=1e-9)
        self.assertAlmostEqual(regions[1].lower / accept_end, 1.0, delta=1e-9)
        self.assertAlmostEqual(regions[1].upper / reject_start, 1.0, delta=1e-9)
        self.assertAlmostEqual(regions[2].lower / reject_start, 1.0, delta=1e-9)
        d = three_action_decision(10.0, s, spec)
        self.assertEqual(d.action, "retest")
        self.assertAlmostEqual(d.loss_retest, 0.05, delta=1e-15)
        self.assertAlmostEqual(
            d.retest_information_value, min(d.loss_accept, d.loss_reject), delta=1e-15
        )

    def test_costly_retest_leaves_only_the_switch_point(self) -> None:
        """When retesting is too dear, accept and reject switch at one point."""
        spec = ThreeActionSpec(10.0, 10.0, 2.0, 1.7, 0.0)
        result = three_action_regions(0.3, spec)
        self.assertTrue(result.retest_never_optimal)
        self.assertEqual([r.action for r in result.regions], ["accept", "reject"])
        expected = 10.0 + 0.3 * N01.inv_cdf(2.0 / 12.0)
        self.assertAlmostEqual(result.switch_point / expected, 1.0, delta=1e-12)
        self.assertAlmostEqual(result.regions[0].upper / expected, 1.0, delta=1e-9)

    def test_finite_retest_against_brute_force_quadrature(self) -> None:
        """Boundaries equalize the losses of the neighbouring actions."""
        spec = ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.1)
        s = 0.3
        result = three_action_regions(s, spec)
        self.assertEqual(
            [r.action for r in result.regions], ["accept", "retest", "reject"]
        )
        for edge, (left, right) in zip(
            (result.regions[0].upper, result.regions[1].upper),
            (("accept", "retest"), ("retest", "reject")),
            strict=True,
        ):
            p = N01.cdf((edge - 10.0) / s)
            loss = {
                "accept": 10.0 * p,
                "reject": 2.0 * (1.0 - p),
                "retest": 0.05 + brute_force_terminal(edge, s, spec),
            }
            self.assertAlmostEqual(loss[left], loss[right], delta=1e-7)
            third = ({"accept", "reject", "retest"} - {left, right}).pop()
            self.assertGreater(loss[third], loss[left] - 1e-9)
        d = three_action_decision(10.0, s, spec)
        self.assertAlmostEqual(
            d.terminal_loss_after_retest,
            brute_force_terminal(10.0, s, spec),
            delta=1e-7,
        )
        self.assertGreater(d.retest_information_value, 0.0)
        self.assertLessEqual(
            d.retest_information_value, min(d.loss_accept, d.loss_reject)
        )

    def test_retest_value_between_useless_and_perfect(self) -> None:
        """The information value rises as the retest noise falls."""
        values = []
        for noise in (math.inf, 1.0, 0.1, 0.01, 0.0):
            spec = ThreeActionSpec(10.0, 10.0, 2.0, 0.0, noise)
            values.append(
                three_action_decision(10.0, 0.3, spec).retest_information_value
            )
        self.assertAlmostEqual(values[0], 0.0, delta=1e-12)
        self.assertEqual(values, sorted(values))

    def test_lower_limit_mirrors_the_upper_limit(self) -> None:
        """A lower limit gives the mirror image of the regions."""
        up = three_action_regions(0.3, ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.1))
        low = three_action_regions(
            0.3, ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.1, side="lower")
        )
        self.assertEqual(
            [r.action for r in low.regions], ["reject", "retest", "accept"]
        )
        self.assertAlmostEqual(
            low.regions[0].upper, 20.0 - up.regions[1].upper, delta=1e-9
        )
        self.assertAlmostEqual(
            low.regions[1].upper, 20.0 - up.regions[0].upper, delta=1e-9
        )

    def test_deterministic_posterior_and_validation(self) -> None:
        """Zero spread is a step; a value at the limit conforms; bad inputs fail."""
        spec = ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.1)
        at_limit = three_action_decision(10.0, 0.0, spec)
        self.assertEqual(at_limit.nonconformity_probability, 0.0)
        self.assertEqual(at_limit.action, "accept")
        self.assertEqual(three_action_decision(10.5, 0.0, spec).action, "reject")
        with self.assertRaises(ValueError):
            three_action_decision(10.0, -1.0, spec)
        with self.assertRaises(ValueError):
            three_action_regions(0.0, spec)
        with self.assertRaises(ValueError):
            ThreeActionSpec(10.0, 0.0, 2.0, 0.05, 0.1)
        with self.assertRaises(ValueError):
            ThreeActionSpec(10.0, 10.0, 2.0, -0.05, 0.1)
        with self.assertRaises(ValueError):
            ThreeActionSpec(10.0, 10.0, 2.0, 0.05, -0.1)
        with self.assertRaises(ValueError):
            ThreeActionSpec(10.0, 10.0, 2.0, 0.05, 0.1, side="both")


if __name__ == "__main__":
    unittest.main()
