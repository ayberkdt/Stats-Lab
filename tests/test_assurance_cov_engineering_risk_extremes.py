"""Refusals and edge exits of the extreme value analysis routines.

Expected values are closed forms: the GPD survival function equals one at its
location, so the yearly rate of exceeding the threshold itself is the annual
exceedance rate; the Poisson chance of an exceedance in ``t`` years is
``1 - exp(-lambda t)``; the mean excess of the excesses ``(1, 2)`` is ``1.5``
with sample standard deviation ``sqrt(1/2)``, so its normal limits are
``1.5 +/- z sqrt(1/2) / sqrt(2)``. The probability-weighted-moment estimator
of the sample ``(0, 0, 0, 5)`` has ``l1 = l2``, hence a zero scale and a
refusal. The other cases are refusals, checked by exception type and a
fragment of the message that names the reason.
"""

from __future__ import annotations

import dataclasses
import math
import unittest
from statistics import NormalDist

from uncertis.engineering.risk.hazard.extremes import (
    ExceedanceRate,
    GEVFit,
    _profile_endpoint,
    block_maxima,
    decluster_runs,
    exceedance_rate,
    fit_gev,
    fit_gpd,
    fit_pot,
    mean_residual_life,
    pot_return_level,
    sample_l_moments,
    threshold_stability,
)


def _gev_quantile_sample(n: int, mu: float, sigma: float, xi: float) -> list[float]:
    """Return ``n`` GEV quantiles at the plotting positions ``(i + 1/2) / n``.

    The quantile function is ``mu + sigma ((-ln p)^(-xi) - 1) / xi``; the
    list is permuted by a fixed stride so that the order carries no trend.
    """
    values = [
        mu + sigma * ((-math.log((i + 0.5) / n)) ** (-xi) - 1.0) / xi for i in range(n)
    ]
    return [values[(7 * i) % n] for i in range(n)]


class GEVInputTests(unittest.TestCase):
    """Argument checks of the block-maxima layer."""

    def test_block_size_must_be_an_integer(self) -> None:
        """A float or a bool is not a block size."""
        for bad in (2.0, True):
            with self.subTest(block_size=bad):
                with self.assertRaisesRegex(TypeError, "block_size must be an integer"):
                    block_maxima([1.0, 2.0, 3.0, 4.0], bad)  # type: ignore[arg-type]

    def test_too_few_maxima(self) -> None:
        """Two maxima do not determine a three-parameter law."""
        with self.assertRaisesRegex(ValueError, "at least three block maxima"):
            fit_gev([1.0, 2.0])

    def test_confidence_must_be_inside_the_unit_interval(self) -> None:
        """A confidence of 1 has no finite interval and is refused."""
        fit = fit_gev(_gev_quantile_sample(20, 10.0, 2.0, 0.1))
        with self.assertRaisesRegex(ValueError, r"strictly inside \(0, 1\)"):
            fit.return_level(10.0, confidence=1.0)

    def test_missing_or_unusable_covariance(self) -> None:
        """Without a covariance, or with a non-finite one, no Wald interval exists."""
        fit = fit_gev(_gev_quantile_sample(20, 10.0, 2.0, 0.1))
        bare = GEVFit(fit.maxima, dataclasses.replace(fit.fit, covariance=None))
        with self.assertRaisesRegex(ArithmeticError, "no covariance"):
            bare.return_level(10.0)
        nan_cov = tuple(tuple(math.nan for _ in range(3)) for _ in range(3))
        broken = GEVFit(fit.maxima, dataclasses.replace(fit.fit, covariance=nan_cov))
        with self.assertRaisesRegex(ArithmeticError, "covariance is unavailable"):
            broken.return_level(10.0)


class ProfileTests(unittest.TestCase):
    """Profile-likelihood intervals without a covariance, and the endpoint search."""

    def test_stride_does_not_change_the_profile_interval(self) -> None:
        """Without a covariance the search stride is a fraction of the scale.

        The stride only decides where the bracket search starts; the
        endpoints are roots of the same deviance equation, so they agree
        with those of the fit that has a covariance. Each endpoint is a Brent
        root with absolute tolerance ``1e-9 (1 + |outer|)``, about 5e-8 at
        these magnitudes; 1e-6 allows for the two searches stopping at
        different points of that tolerance.
        """
        fit = fit_gev(_gev_quantile_sample(20, 10.0, 2.0, 0.1))
        bare = GEVFit(fit.maxima, dataclasses.replace(fit.fit, covariance=None))
        full = fit.profile_return_level(50.0)
        without = bare.profile_return_level(50.0)
        self.assertEqual(without.method, "profile")
        self.assertTrue(math.isnan(without.standard_error))
        self.assertLess(without.lower, without.level)
        self.assertGreater(without.upper, without.level)
        self.assertAlmostEqual(without.lower, full.lower, delta=1e-6)
        self.assertAlmostEqual(without.upper, full.upper, delta=1e-6)

    def test_level_beyond_float_range_has_no_feasible_start(self) -> None:
        """A return level near 1e307 needs ``log sigma > 700``: no start is feasible.

        The profile log-likelihood is documented to be ``-inf`` then.
        """
        fit = fit_gev(_gev_quantile_sample(20, 10.0, 2.0, 0.1))
        self.assertEqual(fit.profile_log_likelihood(1e307, 50.0), -math.inf)

    def test_endpoint_search_finds_a_simple_crossing(self) -> None:
        """``excess(x) = x^2 - 4`` is negative at 0 and crosses zero at 2."""
        root = _profile_endpoint(lambda x: x * x - 4.0, 0.0, 1.0)
        self.assertAlmostEqual(root, 2.0, delta=1e-8)
        root = _profile_endpoint(lambda x: x * x - 4.0, 0.0, -1.0)
        self.assertAlmostEqual(root, -2.0, delta=1e-8)

    def test_endpoint_search_reports_infinity_when_never_crossed(self) -> None:
        """A deviance that stays below the critical value gives a signed infinity."""
        self.assertEqual(_profile_endpoint(lambda x: -1.0, 0.0, 1.0), math.inf)
        self.assertEqual(_profile_endpoint(lambda x: -1.0, 0.0, -1.0), -math.inf)

    def test_endpoint_search_stops_at_the_edge_of_the_feasible_region(self) -> None:
        """Infeasible (infinite) deviance beyond 6, finite and negative before it.

        The expansion reaches ``x = 7`` where the excess is infinite, never
        a usable bracket end; bisecting inward keeps the inner end below 6
        and the outer end at or above it, so after 60 halvings the midpoint
        is 6 to within ``4 / 2^60``.
        """

        def excess(x: float) -> float:
            """Return -1 below 6 and infinity from 6 on."""
            return -1.0 if x < 6.0 else math.inf

        self.assertAlmostEqual(_profile_endpoint(excess, 0.0, 1.0), 6.0, delta=1e-12)


class GPDFitTests(unittest.TestCase):
    """Estimator refusals of the generalized Pareto layer."""

    def test_l_moments_need_four_observations(self) -> None:
        """Three observations leave the fourth L-moment undefined."""
        with self.assertRaisesRegex(ValueError, "at least four observations"):
            sample_l_moments([1.0, 2.0, 3.0])

    def test_pwm_with_a_single_nonzero_excess(self) -> None:
        """For ``(0, 0, 0, 5)``: ``b0 = b1 = 5/4``, ``l1 = l2``, scale 0.

        ``sigma = l1 (l1 / l2 - 1) = 0`` is not a scale, so the estimate is
        refused rather than returned.
        """
        with self.assertRaisesRegex(ValueError, "non-positive scale"):
            fit_gpd([0.0, 0.0, 0.0, 5.0], method="pwm")

    def test_mle_needs_three_excesses(self) -> None:
        """Two distinct excesses pass the PWM rule but not maximum likelihood."""
        with self.assertRaisesRegex(ValueError, "at least three excesses"):
            fit_gpd([1.0, 2.0])


class ThresholdDiagnosticsTests(unittest.TestCase):
    """Default grids, skipped thresholds and argument types."""

    def test_default_grid_needs_more_observations_than_the_minimum(self) -> None:
        """Five observations cannot leave five exceedances."""
        with self.assertRaisesRegex(ValueError, "too few observations"):
            mean_residual_life([1.0, 2.0, 3.0, 4.0, 5.0])

    def test_flat_lower_part_gives_a_single_threshold(self) -> None:
        """Eight equal values and two larger ones: the grid is the minimum alone.

        The excesses over 1 are ``(1, 2)``: mean ``1.5``, sample sd
        ``sqrt(1/2)``, half-width ``z sqrt(1/2) / sqrt(2) = z / 2``.
        """
        values = [1.0] * 8 + [2.0, 3.0]
        points = mean_residual_life(values, min_exceedances=2)
        self.assertEqual(len(points), 1)
        point = points[0]
        z = NormalDist().inv_cdf(0.975)
        self.assertEqual(point.threshold, 1.0)
        self.assertEqual(point.exceedances, 2)
        self.assertEqual(point.mean_excess, 1.5)
        self.assertAlmostEqual(point.lower, 1.5 - 0.5 * z, delta=1e-12)
        self.assertAlmostEqual(point.upper, 1.5 + 0.5 * z, delta=1e-12)

    def test_thresholds_with_too_few_exceedances_are_skipped(self) -> None:
        """A threshold leaving one exceedance is dropped, the other is kept."""
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        points = mean_residual_life(values, [1.0, 4.5], min_exceedances=2)
        self.assertEqual([p.threshold for p in points], [1.0])
        self.assertEqual(points[0].exceedances, 4)
        self.assertEqual(points[0].mean_excess, 2.5)

    def test_min_exceedances_checks(self) -> None:
        """Type and lower bound of ``min_exceedances`` in both diagnostics."""
        values = [float(v) for v in range(1, 21)]
        with self.assertRaisesRegex(TypeError, "must be an integer"):
            mean_residual_life(values, min_exceedances=2.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least two"):
            mean_residual_life(values, min_exceedances=1)
        with self.assertRaisesRegex(TypeError, "must be an integer"):
            threshold_stability(values, [1.0], min_exceedances=True)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least three"):
            threshold_stability(values, [1.0], min_exceedances=2)

    def test_stability_without_covariance_has_nan_limits(self) -> None:
        """Uniform data push the MLE to ``xi < -1`` where no covariance exists.

        The limits are then ``nan`` (documented) while the point estimates
        stay: the modified scale is ``sigma - xi u`` of the fit at that
        threshold.
        """
        values = [float(v) for v in range(1, 41)]
        points = threshold_stability(values, [10.0], min_exceedances=5)
        self.assertEqual(len(points), 1)
        point = points[0]
        fit = fit_gpd([v - 10.0 for v in values if v > 10.0], threshold=10.0)
        self.assertIsNone(fit.covariance)
        self.assertEqual(point.exceedances, 30)
        self.assertEqual(point.xi, fit.xi)
        self.assertAlmostEqual(
            point.modified_scale, fit.sigma - fit.xi * 10.0, delta=1e-12
        )
        for limit in (
            point.xi_lower,
            point.xi_upper,
            point.modified_scale_lower,
            point.modified_scale_upper,
        ):
            self.assertTrue(math.isnan(limit))

    def test_stability_skips_sparse_thresholds(self) -> None:
        """A threshold with fewer excesses than required yields no point."""
        values = [float(v) for v in range(1, 21)]
        self.assertEqual(threshold_stability(values, [19.0], min_exceedances=3), ())


class ExceedanceTests(unittest.TestCase):
    """Rate model validation and declustering refusals."""

    def test_counts_must_be_integers_and_frequency_positive(self) -> None:
        """Float counts are a type error; zero frequency is a value error."""
        with self.assertRaisesRegex(TypeError, "exceedances must be an integer"):
            ExceedanceRate(2.0, 10, 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "observations must be an integer"):
            ExceedanceRate(2, True, 1.0)  # type: ignore[arg-type]
        with self.assertRaisesRegex(
            ValueError, "observations_per_year must be positive"
        ):
            ExceedanceRate(2, 10, 0.0)

    def test_probability_of_exceedance(self) -> None:
        """Zero years gives 0; two years at rate 4 per year gives ``1 - e^-8``."""
        rate = ExceedanceRate(2, 10, 20.0)
        self.assertEqual(rate.annual_rate, 4.0)
        self.assertEqual(rate.probability_of_exceedance(0.0), 0.0)
        self.assertAlmostEqual(
            rate.probability_of_exceedance(2.0) / (1.0 - math.exp(-8.0)),
            1.0,
            delta=1e-14,
        )
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            rate.probability_of_exceedance(-1.0)

    def test_nothing_above_the_threshold(self) -> None:
        """Rate, declustering and the POT fit refuse a threshold above all data."""
        values = [1.0, 2.0, 3.0]
        with self.assertRaisesRegex(ValueError, "no observation exceeds"):
            exceedance_rate(values, 10.0)
        with self.assertRaisesRegex(ValueError, "no observation exceeds"):
            decluster_runs(values, 10.0, 1)
        with self.assertRaisesRegex(ValueError, "no observation exceeds"):
            fit_pot(values, 10.0)

    def test_run_length_checks(self) -> None:
        """The run length must be a positive integer."""
        with self.assertRaisesRegex(TypeError, "run_length must be an integer"):
            decluster_runs([1.0, 2.0], 0.5, 1.5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "run_length must be positive"):
            decluster_runs([1.0, 2.0], 0.5, 0)


class PeaksOverThresholdTests(unittest.TestCase):
    """Return-level inputs and the rate of exceeding a level."""

    def test_return_level_argument_checks(self) -> None:
        """Probability, frequency and period are validated by name."""
        with self.assertRaisesRegex(ValueError, r"lie in \(0, 1\]"):
            pot_return_level(0.0, 1.0, 0.1, 1.5, 1.0, 100.0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            pot_return_level(0.0, 1.0, 0.1, 0.1, 0.0, 100.0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            pot_return_level(0.0, 1.0, 0.1, 0.1, 1.0, -5.0)
        with self.assertRaisesRegex(ValueError, "too short"):
            pot_return_level(0.0, 1.0, 0.1, 0.1, 1.0, 5.0)

    def test_return_level_closed_form(self) -> None:
        """``u + sigma (e^(xi l) - 1) / xi`` with ``l = ln(m zeta)``.

        ``u = 2, sigma = 1.5, xi = 0.25, zeta = 0.1, n_y = 10, N = 100``:
        ``m zeta = 100`` and the level is ``2 + 6 (100^0.25 - 1)``.
        """
        level = pot_return_level(2.0, 1.5, 0.25, 0.1, 10.0, 100.0)
        expected = 2.0 + 1.5 * (100.0**0.25 - 1.0) / 0.25
        self.assertAlmostEqual(level / expected, 1.0, delta=1e-12)

    def test_rate_of_exceeding_the_threshold_itself(self) -> None:
        """The GPD survival function is 1 at its location, so the rate is lambda.

        Levels below the threshold are refused.
        """
        values = [float(v) for v in range(1, 41)]
        fit = fit_pot(values, 30.0, observations_per_year=10.0, method="pwm")
        self.assertEqual(fit.threshold, 30.0)
        self.assertAlmostEqual(
            fit.annual_exceedance_rate(30.0), fit.rate.annual_rate, delta=1e-15
        )
        with self.assertRaisesRegex(ValueError, "below the threshold"):
            fit.annual_exceedance_rate(29.9)


if __name__ == "__main__":
    unittest.main()
