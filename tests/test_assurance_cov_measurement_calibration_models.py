"""Guard branches of the calibration models module.

Refusals are checked for exception type and the reason in the message.
Closed forms used: ``chi^2 = RMSR^2 (N - k)``; a double real root of
``(t - 1/3)^2``; the real roots of ``t^3 - t`` and of ``(t^2 - 1)^2 + 1``;
for the exact bootstrap of a logistic fit with intercept 0 and slope 0 on
three equally spaced points every outcome pattern has probability 1/8, the
fitted slope of a pattern is exactly zero when ``y_0 = y_2`` (the score for
the slope is ``y_2 - y_0``), and patterns without a finite maximum-likelihood
estimate are the constant patterns and the monotone ones.

References:
    [EQ-MEAS-CAL-007], [EQ-MEAS-CAL-008], [EQ-MEAS-CAL-011],
    [EQ-MEAS-CAL-012], [EQ-MEAS-CAL-013], [EQ-MEAS-CAL-014],
    [REF-MCCULLAGH-NELDER-1989], [REF-EFRON-1979].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement.calibration.calibration_models import (
    ExactRatioBootstrap,
    LogisticRatioFit,
    bootstrap_pairs,
    boxplot_rule,
    chi_square_from_rmsr,
    fourier_curve_area,
    guenther_possolo_fit,
    guenther_possolo_monte_carlo,
    information_criteria,
    logistic_ratio_fit,
    origin_line_fit,
    origin_line_posterior,
    poisson_goodness_of_fit,
    poisson_jeffreys_posterior,
    polygon_area,
    polynomial_degree_tests,
    proportional_eiv_fit,
    proportional_eiv_monte_carlo,
    real_polynomial_roots,
)


class SmallGuards(unittest.TestCase):
    """Argument checks of the information-criterion and area helpers."""

    def test_information_criteria_refuses_bad_input(self) -> None:
        """A negative ``chi^2`` and ``N <= k + 1`` or ``k < 1`` are refused."""
        with self.assertRaisesRegex(ValueError, "chi_square must be non-negative"):
            information_criteria(-1.0, 10, 2)
        for n, k in ((3, 2), (10, 0)):
            with (
                self.subTest(n=n, k=k),
                self.assertRaisesRegex(ValueError, "must exceed n_parameters"),
            ):
                information_criteria(1.0, n, k)

    def test_chi_square_from_rmsr(self) -> None:
        """``chi^2 = 2^2 (10 - 4) = 24``; a negative RMSR or ``N <= k`` is refused."""
        self.assertEqual(chi_square_from_rmsr(2.0, 10, 4), 24.0)
        with self.assertRaisesRegex(ValueError, "rmsr must be non-negative"):
            chi_square_from_rmsr(-1.0, 10, 4)
        with self.assertRaisesRegex(ValueError, "N must exceed k"):
            chi_square_from_rmsr(1.0, 4, 4)

    def test_polygon_area_needs_three_vertices(self) -> None:
        """Two vertices enclose nothing and are refused."""
        with self.assertRaisesRegex(ValueError, "at least three vertices"):
            polygon_area([(0.0, 0.0), (1.0, 1.0)])

    def test_collinear_polygon_is_degenerate(self) -> None:
        """Three collinear vertices have zero area and no orientation."""
        result = polygon_area([(0.0, 0.0), (1.0, 1.0), (2.0, 2.0)])
        self.assertEqual(result.signed_area, 0.0)
        self.assertEqual(result.orientation, "degenerate")

    def test_fourier_curve_area_needs_equal_non_empty_lists(self) -> None:
        """Empty lists and lists of different length are refused."""
        with self.assertRaisesRegex(ValueError, "same length"):
            fourier_curve_area([], [], [], [])
        with self.assertRaisesRegex(ValueError, "same length"):
            fourier_curve_area([1.0], [0.0], [0.0], [1.0, 2.0])


class ProportionalEIVGuards(unittest.TestCase):
    """The errors-in-variables slope refuses inputs that identify nothing."""

    def test_non_positive_uncertainty_is_refused(self) -> None:
        """A zero standard uncertainty of ``x`` is refused with its name."""
        with self.assertRaisesRegex(ValueError, "u_x must be positive"):
            proportional_eiv_fit([1.0, 2.0], [0.0, 0.1], [1.0, 2.0], [0.1, 0.1])

    def test_length_and_count(self) -> None:
        """One point, or unequal lengths, are refused."""
        with self.assertRaisesRegex(ValueError, "at least two points"):
            proportional_eiv_fit([1.0], [0.1], [1.0], [0.1])
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            proportional_eiv_fit([1.0, 2.0], [0.1, 0.1], [1.0], [0.1, 0.1])

    def test_all_negative_ratios_do_not_identify_the_slope(self) -> None:
        """With ``x < 0`` and positive responses no positive slope is scanned."""
        with self.assertRaisesRegex(ValueError, "no positive ratio"):
            proportional_eiv_fit([-1.0, -2.0], [0.1, 0.1], [1.0, 2.0], [0.1, 0.1])

    def test_opposite_signs_have_no_interior_minimum(self) -> None:
        """Data ``x = (1, -100)``, response ``(1, 1)`` minimize at a negative slope."""
        with self.assertRaisesRegex(ValueError, "no interior minimum"):
            proportional_eiv_fit([1.0, -100.0], [0.1, 0.1], [1.0, 1.0], [0.1, 0.1])

    def test_monte_carlo_guards_and_wide_replicates(self) -> None:
        """Lengths and replicate count are checked; wide noise still gives a slope.

        With uncertainties of 0.5 on data whose slope is about 1, many
        replicate slopes leave the 3 percent bracket around the fitted slope
        and are found by the full scan instead; the simulated standard
        deviation must then be positive and the interval must bracket the
        fitted slope.
        """
        ux = [0.1] * 4
        fit = proportional_eiv_fit(
            [1.0, 2.0, 3.0, 4.0], ux, [1.1, 1.9, 3.2, 3.9], [0.1] * 4
        )
        with self.assertRaisesRegex(ValueError, "replicates must be >= 100"):
            proportional_eiv_monte_carlo(fit, ux, ux, replicates=99)
        with self.assertRaisesRegex(ValueError, "lengths must match"):
            proportional_eiv_monte_carlo(fit, [0.1] * 3, ux)
        wide = [0.5] * 4
        result = proportional_eiv_monte_carlo(fit, wide, wide, replicates=100, seed=1)
        self.assertGreater(result.standard_deviation, 0.0)
        low, high = result.interval
        self.assertLess(low, fit.slope)
        self.assertLess(fit.slope, high)


class PolynomialGuards(unittest.TestCase):
    """Degree tests and real-root finding."""

    def test_degree_tests_need_degree_two(self) -> None:
        """``max_degree = 1`` has no nested comparison."""
        with self.assertRaisesRegex(ValueError, "max_degree must be at least 2"):
            polynomial_degree_tests([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], 1)

    def test_constant_polynomial_has_no_roots_to_find(self) -> None:
        """A constant, even after stripping a zero leading coefficient, is refused."""
        for coefficients in ([5.0], [5.0, 0.0]):
            with (
                self.subTest(coefficients=coefficients),
                self.assertRaisesRegex(ValueError, "degree at least 1"),
            ):
                real_polynomial_roots(coefficients)

    def test_trailing_zero_coefficients_are_stripped(self) -> None:
        """``-1 + t^2 + 0 t^3`` has the roots -1 and 1."""
        self.assertEqual(real_polynomial_roots([-1.0, 0.0, 1.0, 0.0]), (-1.0, 1.0))

    def test_polynomial_without_real_roots(self) -> None:
        """``(t^2 - 1)^2 + 1 = t^4 - 2 t^2 + 2 >= 1`` has no real root."""
        self.assertEqual(real_polynomial_roots([2.0, 0.0, -2.0, 0.0, 1.0]), ())

    def test_double_root_at_a_critical_point(self) -> None:
        """``(t - 1/3)^2`` has the double root 1/3.

        The root is conditioned like ``sqrt(eps)``, about 1.5e-8, so the
        tolerance 1e-6 is a margin of about 70.
        """
        roots = real_polynomial_roots([1.0 / 9.0, -2.0 / 3.0, 1.0])
        self.assertEqual(len(roots), 1)
        self.assertAlmostEqual(roots[0], 1.0 / 3.0, delta=1e-6)

    def test_near_double_root_within_the_documented_scale(self) -> None:
        """A minimum above zero by ``2.5e-14`` is reported as a root.

        ``t^2 - t + 0.25 (1 + 1e-13)`` has its minimum 2.5e-14 at ``t = 1/2``
        and no real root, but the documented tolerance is ``1e-12`` of the
        coefficient scale (here 1), so the critical point is returned.
        """
        roots = real_polynomial_roots([0.25 * (1.0 + 1e-13), -1.0, 1.0])
        self.assertEqual(len(roots), 1)
        self.assertAlmostEqual(roots[0], 0.5, delta=1e-12)


class PoissonGuards(unittest.TestCase):
    """The Poisson summaries refuse empty or inconsistent tables."""

    def test_jeffreys_table_must_be_consistent(self) -> None:
        """Empty tables, unequal lengths and negative entries are refused."""
        with self.assertRaisesRegex(ValueError, "non-empty and equal in length"):
            poisson_jeffreys_posterior([], [])
        with self.assertRaisesRegex(ValueError, "non-empty and equal in length"):
            poisson_jeffreys_posterior([0, 1], [3])
        for values, freqs in (([-1, 1], [2, 2]), ([0, 1], [2, -2])):
            with (
                self.subTest(values=values),
                self.assertRaisesRegex(ValueError, "non-negative"),
            ):
                poisson_jeffreys_posterior(values, freqs)

    def test_jeffreys_needs_a_region(self) -> None:
        """A table whose frequencies are all zero has no region."""
        with self.assertRaisesRegex(ValueError, "at least one region"):
            poisson_jeffreys_posterior([0, 1], [0, 0])

    def test_level_must_be_inside_the_unit_interval(self) -> None:
        """Levels 0 and 1 are refused."""
        for level in (0.0, 1.0):
            with (
                self.subTest(level=level),
                self.assertRaisesRegex(ValueError, "strictly between zero and one"),
            ):
                poisson_jeffreys_posterior([0, 1], [1, 1], level=level)

    def test_goodness_of_fit_needs_consecutive_counts(self) -> None:
        """Counts must run ``0 ... K`` with ``K >= 2``."""
        for values in ([0, 1], [0, 2, 3]):
            with (
                self.subTest(values=values),
                self.assertRaisesRegex(ValueError, "consecutive counts"),
            ):
                poisson_goodness_of_fit(values, [3] * len(values))

    def test_goodness_of_fit_with_too_few_classes(self) -> None:
        """Six regions leave expected frequencies below 5 and pool to two classes."""
        with self.assertRaisesRegex(ValueError, "too few classes"):
            poisson_goodness_of_fit([0, 1, 2], [3, 2, 1])


class LogisticRatioGuards(unittest.TestCase):
    """The logistic ratio fit and its helpers."""

    def test_input_checks(self) -> None:
        """Unequal lengths, fewer than three points, non zero-one outcomes."""
        for x, y in (
            ([1.0, 2.0], [0, 1]),
            ([1.0, 2.0, 3.0], [0, 1]),
            ([1, 2, 3], [0, 2, 1]),
        ):
            with (
                self.subTest(x=x, y=y),
                self.assertRaisesRegex(ValueError, "equal length"),
            ):
                logistic_ratio_fit(x, y)

    def test_both_outcomes_must_occur(self) -> None:
        """All-one outcomes carry no information about a ratio."""
        with self.assertRaisesRegex(ValueError, "both outcomes must occur"):
            logistic_ratio_fit([1.0, 2.0, 3.0], [1, 1, 1])

    def test_separated_data_have_no_estimate(self) -> None:
        """``y`` jumps from 0 to 1 between 2 and 3: the slope diverges."""
        with self.assertRaisesRegex(ValueError, "no finite maximum-likelihood"):
            logistic_ratio_fit([1.0, 2.0, 3.0, 4.0], [0, 0, 1, 1])

    def test_constant_model_log_likelihood_of_a_constant_outcome(self) -> None:
        """All events (or none) is the saturated constant model, ``log L = 0``."""
        fit = LogisticRatioFit(
            0.0, 0.0, (1.0, 0.0, 1.0), math.nan, math.nan, 0.0, 0.0,
            (0.0, 1.0, 2.0), (1, 1, 1),
        )  # fmt: skip
        self.assertEqual(fit.constant_model_log_likelihood(), 0.0)

    def test_profile_drop_with_all_covariates_at_the_ratio(self) -> None:
        """With every ``x`` equal to the ratio the slope is not identified.

        The fitted slope stays 0, so the profile log-likelihood is
        ``4 log(1/2)``; against a recorded maximum of -1 the drop is
        ``max(-1 + 4 log 2, 0)``.
        """
        fit = LogisticRatioFit(
            0.0, 0.0, (1.0, 0.0, 1.0), math.nan, math.nan, 0.0, -1.0,
            (2.0, 2.0, 2.0, 2.0), (0, 1, 0, 1),
        )  # fmt: skip
        self.assertAlmostEqual(
            fit.profile_drop(2.0), 4.0 * math.log(2.0) - 1.0, delta=1e-12
        )

    def test_profile_drop_of_separated_data_is_zero(self) -> None:
        """For separated data the profile supremum is 0, equal to the maximum.

        The Newton iteration does not converge (the slope grows without
        bound) and runs to its iteration limit; the log-likelihood it
        reaches is within 1e-12 of the supremum 0, so the drop vanishes.
        """
        fit = LogisticRatioFit(
            0.0, 1.0, (1.0, 0.0, 1.0), math.nan, math.nan, 0.0, 0.0,
            (1.0, 2.0, 3.0, 4.0), (0, 0, 1, 1),
        )  # fmt: skip
        self.assertAlmostEqual(fit.profile_drop(2.5), 0.0, delta=1e-12)

    def test_exact_bootstrap_refuses_large_samples(self) -> None:
        """Three observations exceed ``max_points = 2``."""
        fit = LogisticRatioFit(
            0.0, 0.0, (1.0, 0.0, 1.0), math.nan, math.nan, 0.0, 0.0,
            (0.0, 1.0, 2.0), (0, 1, 0),
        )  # fmt: skip
        with self.assertRaisesRegex(ValueError, "too many observations"):
            fit.exact_bootstrap(max_points=2)

    def test_exact_bootstrap_masses_of_a_flat_model(self) -> None:
        """Intercept 0, slope 0 on ``x = 0, 1, 2``: eight patterns of mass 1/8.

        The slope score is ``y_2 - y_0``, so the four patterns with
        ``y_0 = y_2`` refit to slope exactly 0 and have no ratio: undefined
        mass 4/8. The two constant patterns and the four monotone patterns
        have no finite estimate: separated mass 6/8. The carried mass is
        one minus the undefined mass, 1/2.
        """
        fit = LogisticRatioFit(
            0.0, 0.0, (1.0, 0.0, 1.0), math.nan, math.nan, 0.0, 0.0,
            (0.0, 1.0, 2.0), (0, 1, 0),
        )  # fmt: skip
        result = fit.exact_bootstrap()
        self.assertAlmostEqual(result.undefined_probability, 0.5, delta=1e-12)
        self.assertAlmostEqual(result.separated_probability, 0.75, delta=1e-12)
        self.assertAlmostEqual(result.total, 0.5, delta=1e-12)

    def test_exact_bootstrap_skips_patterns_of_zero_probability(self) -> None:
        """Saturated fitted probabilities leave only the patterns that can occur.

        Intercept -1000 and slope 1000 on ``x = 0, 1, 2`` give the success
        probabilities 0, 1/2, 1, so only ``y_1`` is random: two patterns of
        mass 1/2, both monotone and therefore separated.
        """
        fit = LogisticRatioFit(
            -1000.0, 1000.0, (1.0, 0.0, 1.0), math.nan, math.nan, 0.0, 0.0,
            (0.0, 1.0, 2.0), (0, 1, 0),
        )  # fmt: skip
        result = fit.exact_bootstrap()
        self.assertEqual(len(result.values), 2)
        self.assertEqual(result.probabilities, (0.5, 0.5))
        self.assertEqual(result.separated_probability, 1.0)
        self.assertEqual(result.undefined_probability, 0.0)


class BootstrapAndPosteriorGuards(unittest.TestCase):
    """Pair bootstrap, boxplot rule, calibration criterion and origin line."""

    def test_bootstrap_pairs_input_checks(self) -> None:
        """Two points, unequal lengths or 99 replicates are refused."""
        with self.assertRaisesRegex(ValueError, "100 replicates are required"):
            bootstrap_pairs(
                lambda x, z: 0.0, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0], replicates=99
            )
        with self.assertRaisesRegex(ValueError, "three points"):
            bootstrap_pairs(lambda x, z: 0.0, [1.0, 2.0], [1.0, 2.0])

    def test_bootstrap_pairs_with_a_failing_statistic(self) -> None:
        """A statistic that raises ``ValueError`` on every resample is reported."""

        def failing(x: object, z: object) -> float:
            """Refuse every sample."""
            raise ValueError("no estimate")

        with self.assertRaisesRegex(ValueError, "failed on almost every resample"):
            bootstrap_pairs(failing, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])

    def test_boxplot_rule_input_checks(self) -> None:
        """Three values, or a zero whisker, are refused."""
        with self.assertRaisesRegex(ValueError, "at least four values"):
            boxplot_rule([1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "positive whisker"):
            boxplot_rule([1.0, 2.0, 3.0, 4.0], whisker=0.0)

    def test_guenther_possolo_input_checks(self) -> None:
        """Two standards or a zero dof are refused; the simulation checks sizes."""
        with self.assertRaisesRegex(ValueError, "three standards"):
            guenther_possolo_fit([0.1, 0.2], [0.01] * 2, [1.0, 2.0], [0.05] * 2, 5.0)
        with self.assertRaisesRegex(ValueError, "positive dof"):
            guenther_possolo_fit(
                [0.1, 0.2, 0.3], [0.01] * 3, [1.0, 2.0, 3.0], [0.05] * 3, 0.0
            )
        fit = guenther_possolo_fit(
            [0.1, 0.2, 0.3], [0.01] * 3, [1.0, 2.1, 2.9], [0.05] * 3, 5.0
        )
        self.assertTrue(fit.converged)
        with self.assertRaisesRegex(ValueError, "replicates must be >= 100"):
            guenther_possolo_monte_carlo(
                fit, [0.01] * 3, [0.05] * 3, 1.5, 0.05, 0.001, replicates=50
            )
        with self.assertRaisesRegex(ValueError, "lengths must match"):
            guenther_possolo_monte_carlo(fit, [0.01] * 2, [0.05] * 3, 1.5, 0.05, 0.001)

    def test_origin_line_fit_input_checks(self) -> None:
        """Unequal lengths, one repeat and an unknown weighting are refused."""
        with self.assertRaisesRegex(ValueError, "two repeats each"):
            origin_line_fit([1.0, 2.0], [1.0, 2.0], [0.1, 0.1], [1, 4])
        with self.assertRaisesRegex(ValueError, "two repeats each"):
            origin_line_fit([1.0, 2.0], [1.0, 2.0], [0.1], [4, 4])
        with self.assertRaisesRegex(ValueError, "weighting must be"):
            origin_line_fit([1.0, 2.0], [1.0, 2.0], [0.1, 0.1], [4, 4], weighting="x")

    def test_origin_line_posterior_input_checks(self) -> None:
        """Unequal lengths and a non-positive prior sd are refused."""
        args = ([1.0, 2.0, 3.0], [1.0, 2.1, 2.9], [0.1] * 3, [4, 4, 4])
        with self.assertRaisesRegex(ValueError, "inconsistent inputs"):
            origin_line_posterior(
                args[0], args[1], args[2], [4, 4], prior_mean=1.0, prior_sd=1.0
            )
        with self.assertRaisesRegex(ValueError, "inconsistent inputs"):
            origin_line_posterior(*args, prior_mean=1.0, prior_sd=0.0)

    def test_origin_line_posterior_with_a_prior_far_from_the_fit(self) -> None:
        """A prior at slope 3 with sd 0.05 holds the posterior, 40 ``u`` from the fit.

        The least-squares slope is 0.99 with ``u = 0.013``. The likelihood
        falls like ``|beta - 1|^-12`` and the prior like a normal density, so
        the posterior sits at the prior, pulled towards the data by about
        ``12 * 0.05^2 / 2 = 0.015``. The reference is the trapezoid sum of
        ``prior(beta) prod_i Q_i(beta)^(-n_i / 2)`` on 4001 points over
        ``3 -/+ 12 * 0.05``, where the density is ``exp(-72)`` of its peak.
        """
        x, y, s, n = [1.0, 2.0, 3.0], [1.0, 2.1, 2.9], [0.1] * 3, [4, 4, 4]
        m0, s0 = 3.0, 0.05
        result = origin_line_posterior(x, y, s, n, prior_mean=m0, prior_sd=s0)
        grid = [m0 + 12.0 * s0 * (i - 2000) / 2000.0 for i in range(4001)]
        logs = []
        for beta in grid:
            total = -0.5 * ((beta - m0) / s0) ** 2
            for xi, yi, si, k in zip(x, y, s, n, strict=True):
                q = (k - 1) * si * si + k * (yi - beta * xi) ** 2
                total -= 0.5 * k * math.log(q)
            logs.append(total)
        top = max(logs)
        density = [math.exp(v - top) for v in logs]
        mass = math.fsum(density)
        mean = math.fsum(b * d for b, d in zip(grid, density, strict=True)) / mass
        var = (
            math.fsum((b - mean) ** 2 * d for b, d in zip(grid, density, strict=True))
            / mass
        )
        self.assertAlmostEqual(mean, 2.98484, delta=1e-5)
        self.assertAlmostEqual(result.mean, mean, delta=1e-8)
        self.assertAlmostEqual(result.sd, math.sqrt(var), delta=1e-8)
        lower, upper = result.interval
        below = math.fsum(d for b, d in zip(grid, density, strict=True) if b < lower)
        above = math.fsum(d for b, d in zip(grid, density, strict=True) if b > upper)
        self.assertAlmostEqual(below / mass, 0.025, delta=2e-3)
        self.assertAlmostEqual(above / mass, 0.025, delta=2e-3)


class ExactBootstrapQuantiles(unittest.TestCase):
    """The weighted quantile of the exact bootstrap distribution."""

    def test_quantile_of_a_step_distribution(self) -> None:
        """Values 1, 2, 3 with mass 0.5, 0.25, 0.25: quantiles 0.5, 0.75, 0.9."""
        dist = ExactRatioBootstrap((1.0, 2.0, 3.0), (0.5, 0.25, 0.25), 0.0, 0.0)
        self.assertEqual(dist.quantile(0.5), 1.0)
        self.assertEqual(dist.quantile(0.75), 2.0)
        self.assertEqual(dist.quantile(0.9), 3.0)


if __name__ == "__main__":
    unittest.main()
