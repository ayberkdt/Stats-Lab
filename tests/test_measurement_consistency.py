"""Tests for GLS fusion, consistency screens, NIS/NEES and Schur elimination.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name, or from a closed form recomputed here at relative 1e-12.
Monte Carlo runs are independent checks within a few standard errors with a
fixed seed, never expected values.

References:
    [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001], [REF-BIRGE-1932],
    [REF-GOLUB-VANLOAN-2013].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    chi_square_quantile,
    eliminate_nuisance,
    fisher_information,
    gls_fusion,
    gls_fusion_from_source_graph,
    linear_kalman_filter,
    nees_statistics,
    nees_test,
    nis_test,
    normalized_statistics_test,
    offset_intercept_jacobian,
    random_walk_steady_state,
    screen_inconsistent,
)
from uncertis.numerics.linalg import LowRankPlusDiagonalCovariance
from uncertis.uq import (
    MeasurementSource,
    SourceGraph,
    SourceObservation,
    SourceScope,
)


class Rel(unittest.TestCase):
    """Comparison at relative 1e-12."""

    def assertRel(self, actual: float, expected: float, tol: float = 1e-12) -> None:
        """Assert relative agreement.

        Args:
            actual: Computed value.
            expected: Recomputed analytic value.
            tol: Relative tolerance.

        References:
            [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001]. No mathematical equation is
            evaluated.

        """
        self.assertLessEqual(
            abs(actual - expected), tol * max(abs(expected), 1e-300), f"{actual}"
        )


def shared_reference_graph() -> SourceGraph:
    """Return two readings of one reference (FX-02-SHARED-REF: 4 and 1).

    References:
        [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

    """
    return SourceGraph(
        [
            MeasurementSource("ref", 2.0, scope=SourceScope.REFERENCE, unit="K"),
            MeasurementSource("rep", 1.0, scope=SourceScope.OBSERVATION, unit="K"),
        ],
        [
            SourceObservation("y1", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
            SourceObservation("y2", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}),
        ],
    )


class TestGlsClosedForms(Rel):
    """BLUE and GLS against closed forms."""

    def test_two_correlated_measurements_weights_and_variance(self) -> None:
        """Weights ``(s2^2 - c, s1^2 - c) / (s1^2 + s2^2 - 2c)``."""
        s1, s2, rho = 1.3, 2.1, 0.4
        c = rho * s1 * s2
        cov = ((s1 * s1, c), (c, s2 * s2))
        z = (3.0, 4.5)
        fit = gls_fusion(z, cov)
        den = s1 * s1 + s2 * s2 - 2.0 * c
        w1, w2 = (s2 * s2 - c) / den, (s1 * s1 - c) / den
        self.assertRel(fit.weights[0][0], w1)
        self.assertRel(fit.weights[0][1], w2)
        self.assertRel(fit.estimate[0], w1 * z[0] + w2 * z[1])
        self.assertRel(fit.covariance[0][0], (s1 * s1 * s2 * s2 - c * c) / den)
        self.assertEqual(fit.degrees_of_freedom, 1)
        self.assertRel(fit.chi_square, (z[0] - z[1]) ** 2 / den)
        self.assertRel(fit.birge_ratio, math.sqrt(fit.chi_square))

    def test_fx_02_shared_ref_blue_mean_not_averaged_away(self) -> None:
        """FX-02-SHARED-REF: variance 4.5 of the mean, naive claim 2.5."""
        cov = ((5.0, 4.0), (4.0, 5.0))
        fit = gls_fusion((10.0, 12.0), cov)
        self.assertRel(fit.covariance[0][0], 4.5)
        self.assertRel(fit.diagonal_claimed_covariance[0][0], 2.5)
        self.assertRel(fit.diagonal_true_covariance[0][0], 4.5)
        self.assertRel(fit.estimate[0], 11.0)
        # variance of the difference of the two readings is 2
        self.assertRel(cov[0][0] + cov[1][1] - 2.0 * cov[0][1], 2.0)
        self.assertRel(fit.chi_square, 4.0 / 2.0)

    def test_fx_02_shared_ref_from_source_graph_and_low_rank(self) -> None:
        """The graph covariance and a low-rank covariance give the same fit."""
        values = (10.0, 12.0)
        by_graph = gls_fusion_from_source_graph(shared_reference_graph(), values)
        low_rank = LowRankPlusDiagonalCovariance((1.0, 1.0), ((2.0,), (2.0,)))
        by_low_rank = gls_fusion(values, low_rank)
        self.assertRel(by_graph.covariance[0][0], 4.5)
        self.assertRel(by_low_rank.covariance[0][0], 4.5)
        self.assertRel(by_graph.chi_square, by_low_rank.chi_square)
        # more readings of the same reference do not shrink the shared part
        graph = SourceGraph(
            shared_reference_graph().sources,
            [
                SourceObservation(
                    f"y{i}", {"ref": 1.0, "rep": 1.0}, {"reference": "R1"}
                )
                for i in range(50)
            ],
        )
        many = gls_fusion_from_source_graph(graph, (10.0,) * 50)
        self.assertRel(many.covariance[0][0], 4.0 + 1.0 / 50.0)
        self.assertRel(many.diagonal_claimed_covariance[0][0], 5.0 / 50.0)

    def test_gls_with_identity_covariance_equals_ols_line(self) -> None:
        """Identity covariance gives the ordinary least squares line."""
        x = (0.0, 1.0, 2.0, 3.0, 4.0)
        y = (1.1, 2.9, 5.2, 7.1, 8.8)
        design = tuple((1.0, xi) for xi in x)
        ident = tuple(tuple(1.0 if i == j else 0.0 for j in range(5)) for i in range(5))
        fit = gls_fusion(y, ident, design)
        n = len(x)
        mx, my = sum(x) / n, sum(y) / n
        sxx = sum((xi - mx) ** 2 for xi in x)
        slope = sum((xi - mx) * (yi - my) for xi, yi in zip(x, y, strict=True)) / sxx
        intercept = my - slope * mx
        self.assertRel(fit.estimate[1], slope)
        self.assertRel(fit.estimate[0], intercept)
        self.assertRel(fit.covariance[1][1], 1.0 / sxx)
        rss = sum(
            (yi - intercept - slope * xi) ** 2 for xi, yi in zip(x, y, strict=True)
        )
        self.assertRel(fit.chi_square, rss)
        self.assertEqual(fit.degrees_of_freedom, 3)

    def test_fx_11_offset_confounding_gls_matches_schur(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: GLS variance of c is the Schur 6/5."""
        design = offset_intercept_jacobian(5, anchor=True)
        z = (1.0, 1.1, 0.9, 1.2, 0.8, 0.3)
        ident = tuple(tuple(1.0 if i == j else 0.0 for j in range(6)) for i in range(6))
        fit = gls_fusion(z, ident, design)
        self.assertRel(fit.covariance[0][0], 1.2)
        # without the anchor the quantity is not estimable
        bare = offset_intercept_jacobian(5)
        ident5 = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(5)) for i in range(5)
        )
        with self.assertRaises(ValueError):
            gls_fusion(z[:5], ident5, bare)

    def test_singular_covariance_refused(self) -> None:
        """A singular covariance needs a support-aware treatment."""
        with self.assertRaises(ValueError):
            gls_fusion((1.0, 2.0), ((1.0, 1.0), (1.0, 1.0)))

    def test_birge_ratio_near_one_under_the_model_monte_carlo(self) -> None:
        """Mean chi-square is its dof; the Birge ratio exceeds 1 with a bias."""
        rng = random.Random(20261202)
        n, runs = 5, 3000
        cov = tuple(
            tuple(4.0 + (1.0 if i == j else 0.0) for j in range(n)) for i in range(n)
        )
        chis: list[float] = []
        estimates: list[float] = []
        for _ in range(runs):
            shared = rng.gauss(0.0, 2.0)
            z = tuple(10.0 + shared + rng.gauss(0.0, 1.0) for _ in range(n))
            fit = gls_fusion(z, cov)
            chis.append(fit.chi_square)
            estimates.append(fit.estimate[0])
        dof = n - 1
        mean_chi = sum(chis) / runs
        mcse = math.sqrt(2.0 * dof / runs)
        self.assertLess(abs(mean_chi - dof), 4.0 * mcse)
        mean_est = sum(estimates) / runs
        var_est = sum((e - mean_est) ** 2 for e in estimates) / (runs - 1)
        claimed = gls_fusion((1.0,) * n, cov).covariance[0][0]
        self.assertRel(claimed, 4.0 + 1.0 / n)
        self.assertLess(abs(var_est - claimed), 4.0 * claimed * math.sqrt(2.0 / runs))
        # one reading with a +3 bias inflates the Birge ratio
        biased = gls_fusion((10.0, 10.0, 10.0, 10.0, 13.0), cov)
        self.assertGreater(biased.chi_square, 1.0)
        independent = tuple(
            tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n)
        )
        off = gls_fusion((10.0, 10.0, 10.0, 10.0, 13.0), independent)
        self.assertRel(off.chi_square, 7.2)
        self.assertRel(off.birge_ratio, math.sqrt(7.2 / 4.0))
        self.assertGreater(off.birge_ratio, 1.3)
        self.assertGreater(off.scaled_covariance[0][0], off.covariance[0][0])


class TestScreen(Rel):
    """Normalized residuals and the leave-one-out check."""

    def test_two_measurements_leave_one_out_closed_form(self) -> None:
        """With n = 2 both statistics are the difference over its sd."""
        cov = ((5.0, 4.0), (4.0, 5.0))
        out = screen_inconsistent((10.0, 13.0), cov)
        expected = 3.0 / math.sqrt(2.0)
        self.assertRel(abs(out.leave_one_out[0]), expected)
        self.assertRel(abs(out.leave_one_out[1]), expected)
        self.assertRel(abs(out.normalized_residuals[0]), expected)

    def test_independent_outlier_flagged_with_explicit_threshold(self) -> None:
        """An outlier is flagged; the threshold and rule are reported."""
        n = 6
        ident = tuple(tuple(1.0 if i == j else 0.0 for j in range(n)) for i in range(n))
        z = (0.1, -0.2, 0.0, 0.15, -0.05, 6.0)
        out = screen_inconsistent(z, ident, alpha=0.05)
        self.assertEqual(out.flagged, (5,))
        self.assertEqual(out.flagged_residual, (5,))
        self.assertRel(out.threshold, 2.6383, 1e-4)
        self.assertIn("Bonferroni", out.threshold_rule)
        # the two statistics agree for independent errors
        for a, b in zip(out.leave_one_out, out.normalized_residuals, strict=True):
            self.assertRel(a, b, 1e-9)
        manual = screen_inconsistent(z, ident, threshold=10.0)
        self.assertEqual(manual.flagged, ())
        self.assertEqual(manual.threshold_rule, "supplied")

    def test_shared_shift_is_modelled_not_flagged(self) -> None:
        """A large common offset inside the modelled shared error is no flag."""
        cov = tuple(
            tuple(4.0 + (1.0 if i == j else 0.0) for j in range(4)) for i in range(4)
        )
        shifted = screen_inconsistent((15.0, 15.1, 14.9, 15.05), cov)
        self.assertEqual(shifted.flagged, ())

    def test_not_estimable_without_the_others(self) -> None:
        """A quantity observed by one sensor has no leave-one-out value."""
        design = ((1.0, 0.0), (0.0, 1.0), (0.0, 1.0))
        ident = tuple(tuple(1.0 if i == j else 0.0 for j in range(3)) for i in range(3))
        out = screen_inconsistent((1.0, 2.0, 2.1), ident, design)
        self.assertTrue(math.isnan(out.leave_one_out[0]))
        self.assertFalse(math.isnan(out.leave_one_out[1]))


class TestChiSquareBounds(Rel):
    """Quantiles and the average-statistic test."""

    def test_quantile_closed_forms(self) -> None:
        """Two degrees of freedom: ``-2 ln(1 - p)``; one: 3.841458820694124."""
        for p in (0.025, 0.5, 0.975):
            self.assertRel(chi_square_quantile(p, 2.0), -2.0 * math.log1p(-p), 1e-12)
        self.assertRel(chi_square_quantile(0.95, 1.0), 3.841458820694124, 1e-12)

    def test_average_bounds_are_quantiles_over_n(self) -> None:
        """Bounds of the average of N chi2(d) are quantiles of chi2(N d) / N."""
        res = normalized_statistics_test((1.0,) * 20, 2, alpha=0.1)
        self.assertRel(res.lower, chi_square_quantile(0.05, 40.0) / 20.0)
        self.assertRel(res.upper, chi_square_quantile(0.95, 40.0) / 20.0)
        wide = normalized_statistics_test(
            (1.0,) * 20, 2, alpha=0.1, effective_samples=5.0
        )
        self.assertLess(wide.lower, res.lower)
        self.assertGreater(wide.upper, res.upper)
        with self.assertRaises(ValueError):
            normalized_statistics_test((), 1)


def simulate_random_walk(
    rng: random.Random, steps: int, q_true: float, r: float
) -> tuple[list[float], list[tuple[float, ...]]]:
    """Simulate a scalar random walk and its noisy observations.

    Args:
        rng: Seeded generator.
        steps: Number of steps.
        q_true: Process variance.
        r: Measurement variance.

    Returns:
        The true states and the observations.

    References:
        [EQ-MEAS-FUS-004]. No mathematical equation is evaluated.

    """
    x = rng.gauss(0.0, 1.0)
    truth: list[float] = []
    obs: list[tuple[float, ...]] = []
    for _ in range(steps):
        x += rng.gauss(0.0, math.sqrt(q_true))
        truth.append(x)
        obs.append((x + rng.gauss(0.0, math.sqrt(r)),))
    return truth, obs


class TestKalmanConsistency(Rel):
    """The local filter, NIS and NEES."""

    def test_fx_11_kf_steady_local_filter_reaches_riccati_fixed_point(self) -> None:
        """FX-11-KF-STEADY: S = P- + r and the posterior variance."""
        q, r = 0.04, 1.0
        run = linear_kalman_filter(
            ((1.0,),),
            ((1.0,),),
            ((q,),),
            ((r,),),
            (0.0,),
            ((1.0,),),
            [(0.0,)] * 120,
        )
        ref = random_walk_steady_state(q, r)
        prior = (q + math.sqrt(q * q + 4.0 * q * r)) / 2.0
        self.assertRel(run.predicted_covariances[-1][0][0], prior, 1e-10)
        self.assertRel(run.innovation_covariances[-1][0][0], prior + r, 1e-10)
        self.assertRel(
            run.filtered_covariances[-1][0][0], ref.posterior_variance, 1e-10
        )
        self.assertRel(run.filtered_covariances[-1][0][0], 0.1809975124, 1e-9)

    def test_nees_of_a_correct_filter_within_bounds_monte_carlo(self) -> None:
        """Independent runs: NEES at fixed steps is chi2(1); mismatch fails."""
        rng = random.Random(1202)
        runs, steps, q, r = 400, 40, 0.04, 1.0
        good: list[list[float]] = [[] for _ in (10, 20, 40)]
        bad_final: list[float] = []
        for _ in range(runs):
            truth, obs = simulate_random_walk(rng, steps, q, r)
            ok = linear_kalman_filter(
                ((1.0,),), ((1.0,),), ((q,),), ((r,),), (0.0,), ((1.0,),), obs
            )
            wrong = linear_kalman_filter(
                ((1.0,),), ((1.0,),), ((q / 20.0,),), ((r,),), (0.0,), ((1.0,),), obs
            )
            for slot, k in enumerate((10, 20, 40)):
                err = ((truth[k - 1] - ok.filtered_means[k - 1][0],),)
                good[slot].append(
                    nees_statistics(err, (ok.filtered_covariances[k - 1],))[0]
                )
            err_w = ((truth[-1] - wrong.filtered_means[-1][0],),)
            bad_final.append(
                nees_statistics(err_w, (wrong.filtered_covariances[-1],))[0]
            )
        for stats in good:
            verdict = normalized_statistics_test(stats, 1, alpha=0.001)
            self.assertTrue(verdict.consistent, verdict)
            self.assertLess(abs(verdict.mean - 1.0), 4.0 * math.sqrt(2.0 / runs))
        verdict_bad = normalized_statistics_test(bad_final, 1, alpha=0.001)
        self.assertFalse(verdict_bad.consistent)
        self.assertGreater(verdict_bad.mean, verdict_bad.upper)

    def test_nees_two_dimensional_constant_velocity_monte_carlo(self) -> None:
        """A two-state filter gives chi2(2) NEES across independent runs."""
        rng = random.Random(77)
        f = ((1.0, 1.0), (0.0, 1.0))
        h = ((1.0, 0.0),)
        q = ((0.01, 0.0), (0.0, 0.01))
        r = ((0.5,),)
        p0 = ((1.0, 0.0), (0.0, 1.0))
        runs, steps = 300, 25
        stats: list[float] = []
        for _ in range(runs):
            x = [rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)]
            obs = []
            truth = []
            for _ in range(steps):
                x = [
                    x[0] + x[1] + rng.gauss(0.0, 0.1),
                    x[1] + rng.gauss(0.0, 0.1),
                ]
                truth.append(tuple(x))
                obs.append((x[0] + rng.gauss(0.0, math.sqrt(0.5)),))
            run = linear_kalman_filter(f, h, q, r, (0.0, 0.0), p0, obs)
            err = (
                (
                    truth[-1][0] - run.filtered_means[-1][0],
                    truth[-1][1] - run.filtered_means[-1][1],
                ),
            )
            stats.append(nees_statistics(err, (run.filtered_covariances[-1],))[0])
        verdict = normalized_statistics_test(stats, 2, alpha=0.001)
        self.assertTrue(verdict.consistent, verdict)
        self.assertLess(abs(verdict.mean - 2.0), 4.0 * math.sqrt(4.0 / runs))

    def test_nis_time_average_single_run_and_mismatch(self) -> None:
        """NIS time average is inside its bounds for the correct filter only."""
        rng = random.Random(5)
        q, r, steps = 0.04, 1.0, 3000
        truth, obs = simulate_random_walk(rng, steps, q, r)
        self.assertEqual(len(truth), steps)
        good = linear_kalman_filter(
            ((1.0,),), ((1.0,),), ((q,),), ((r,),), (0.0,), ((1.0,),), obs
        )
        verdict = nis_test(good.innovations, good.innovation_covariances, alpha=0.001)
        self.assertTrue(verdict.consistent, verdict)
        self.assertEqual(verdict.samples, steps)
        bad = linear_kalman_filter(
            ((1.0,),), ((1.0,),), ((q / 20.0,),), ((r,),), (0.0,), ((1.0,),), obs
        )
        verdict_bad = nis_test(bad.innovations, bad.innovation_covariances, alpha=0.001)
        self.assertFalse(verdict_bad.consistent)
        self.assertGreater(verdict_bad.lag1_autocorrelation, 0.0)
        self.assertLess(verdict_bad.suggested_effective_samples, steps)

    def test_nees_test_wrapper(self) -> None:
        """The wrapper agrees with the statistics and the bounds."""
        errors = ((0.5, -0.5), (1.0, 0.2), (-0.3, 0.1))
        covs = (((1.0, 0.0), (0.0, 1.0)),) * 3
        stats = nees_statistics(errors, covs)
        wrapped = nees_test(errors, covs, alpha=0.05)
        self.assertRel(wrapped.mean, sum(stats) / 3.0)
        self.assertEqual(wrapped.dimension, 2)
        self.assertRel(stats[0], 0.5)


class TestNuisanceElimination(Rel):
    """Schur complement against the inverse of the covariance block."""

    def test_schur_equals_inverse_block_at_1e12(self) -> None:
        """Marginal covariance from the Schur complement is the inverse block."""
        a = (
            (4.0, 1.0, 0.5, 0.2),
            (1.0, 3.0, 0.3, 0.1),
            (0.5, 0.3, 2.0, 0.4),
            (0.2, 0.1, 0.4, 5.0),
        )
        res = eliminate_nuisance(a, (0, 2))
        self.assertIsNotNone(res.marginal_covariance)
        self.assertIsNotNone(res.inverse_block)
        assert res.marginal_covariance is not None
        assert res.inverse_block is not None
        for i in range(2):
            for j in range(2):
                self.assertRel(res.marginal_covariance[i][j], res.inverse_block[i][j])
        self.assertLess(res.relative_discrepancy or 1.0, 1e-12)
        self.assertEqual(res.nuisance, (1, 3))

    def test_fx_11_offset_confounding_effective_information(self) -> None:
        """FX-11-OFFSET-CONFOUNDING: with the anchor the Schur value is 5/6."""
        info = fisher_information(offset_intercept_jacobian(5, anchor=True))
        res = eliminate_nuisance(info, (0,))
        self.assertRel(res.effective_information[0][0], 5.0 - 25.0 / 6.0)
        assert res.marginal_covariance is not None
        self.assertRel(res.marginal_covariance[0][0], 1.2)
        # without the anchor the effective information is zero: not estimable
        bare = eliminate_nuisance(
            fisher_information(offset_intercept_jacobian(5)), (0,)
        )
        self.assertLess(abs(bare.effective_information[0][0]), 1e-12)
        self.assertIsNone(bare.marginal_covariance)
        self.assertIsNone(bare.inverse_block)

    def test_singular_nuisance_block_refused(self) -> None:
        """A non-invertible nuisance block needs an estimability check."""
        with self.assertRaises(ValueError):
            eliminate_nuisance(((1.0, 0.0), (0.0, 0.0)), (0,))
        with self.assertRaises(ValueError):
            eliminate_nuisance(((1.0, 0.5), (0.5, 1.0)), (0, 0))


if __name__ == "__main__":
    unittest.main()
