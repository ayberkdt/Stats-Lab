"""Tests for the Kenward-Roger adjustment of REML mixed-model fits (ADR-0196).

The source (Halekoh and Hojsgaard 2014) prints no example whose data are
all in the paper: the sugar-beet responses and the random-coefficient
simulation are not tabulated, so the printed numbers (denominator df 2 and
20 for the beets, 17.77283 for the unbalanced beets) cannot be reproduced
from the text. The oracles below are the exact cases the paper names, each
computed here without the code under test:

* the balanced split-plot of the paper's Section 3.1 (6 whole plots, 5
  split plots each): the harvesting test has 2 and the sowing test 20
  denominator df, equal to the classical split-plot ANOVA, and its F equals
  the ANOVA ``F`` computed from sums of squares;
* the balanced one-way random-effects model: ``Phi_A = Phi``, ``m = a - 1``
  and the closed-form covariance of the REML variance components;
* the balanced random-coefficient design (Hotelling's ``T^2``): ``m = a - d``
  and ``lambda F`` equals ``(a - d) T^2 / (d (a - 1))``.

No fixture of the roadmap covers this package; the oracle names stand in for
fixture IDs.

References:
    [REF-HALEKOH-HOJSGAARD-2014], [REF-KUZNETSOVA-ETAL-2017],
    [REF-SEARLE-CASELLA-MCCULLOCH-1992].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.stats.inference import (
    fit_linear_mixed_model,
    kenward_roger_covariance,
    kenward_roger_test,
    random_effect,
)
from uncertis.stats.inference.regression.mixed_models import _kr_quantities
from uncertis.stats.inference.testing.sampling_distributions import f_sf

HARVEST = [0.0] * 7 + [1.0]
SOWING = [
    [0.0, 0.0, 0.0] + [1.0 if j == k else 0.0 for j in range(4)] + [0.0]
    for k in range(4)
]


def beets(seed: int, *, drop: bool = False):
    """Return the split-plot design of the paper's Section 3.1 with a response.

    ``drop`` removes the first two split plots of the first whole plot (the
    unbalanced variant of Section 6.8).
    """
    rng = random.Random(seed)
    effect = {(b, h): rng.gauss(0.0, 0.6) for h in range(2) for b in range(3)}
    rows, y, groups, cells = [], [], [], []
    for h in range(2):
        for b in range(3):
            for s in range(5):
                if drop and h == 0 and b == 0 and s in (0, 1):
                    continue
                row = [1.0, float(b == 1), float(b == 2)]
                row += [float(s == k) for k in range(1, 5)]
                row += [float(h == 1)]
                rows.append(row)
                y.append(17.0 + 0.3 * s - 0.2 * h + effect[(b, h)] + rng.gauss(0, 0.5))
                groups.append((b, h))
                cells.append((b, h, s))
    return rows, y, groups, cells


def split_plot_anova(y, cells):
    """Return the classical F statistics of harvesting and sowing time."""
    value = {cell: v for cell, v in zip(cells, y, strict=True)}
    grand = math.fsum(y) / len(y)
    plot_mean = {
        (b, h): math.fsum(value[(b, h, s)] for s in range(5)) / 5
        for b in range(3)
        for h in range(2)
    }
    sow_mean = [
        math.fsum(value[(b, h, s)] for b in range(3) for h in range(2)) / 6
        for s in range(5)
    ]
    diffs = [plot_mean[(b, 0)] - plot_mean[(b, 1)] for b in range(3)]
    mean_diff = math.fsum(diffs) / 3
    var_diff = math.fsum((d - mean_diff) ** 2 for d in diffs) / 2
    f_harvest = mean_diff**2 / (var_diff / 3)
    ss_sow = 6.0 * math.fsum((m - grand) ** 2 for m in sow_mean)
    ss_error = math.fsum(
        (value[(b, h, s)] - plot_mean[(b, h)] - sow_mean[s] + grand) ** 2
        for b in range(3)
        for h in range(2)
        for s in range(5)
    )
    f_sow = (ss_sow / 4) / (ss_error / 20)
    return f_harvest, f_sow


class BalancedSplitPlotTests(unittest.TestCase):
    """Balanced split-plot of Section 3.1: KR equals the classical analysis."""

    @classmethod
    def setUpClass(cls):
        """Fit the shared model once."""
        cls.rows, cls.y, cls.groups, cls.cells = beets(3)
        cls.fit = fit_linear_mixed_model(cls.rows, cls.y, random_effect(cls.groups))

    def test_split_plot_harvest_denominator_df_is_two(self):
        """Split plot harvest denominator df is two."""
        result = kenward_roger_test(self.fit, HARVEST)
        self.assertEqual(result.numerator_df, 1)
        self.assertAlmostEqual(result.denominator_df, 2.0, delta=2e-10)
        self.assertAlmostEqual(result.scaling, 1.0, delta=1e-10)

    def test_split_plot_sowing_denominator_df_is_twenty(self):
        """Split plot sowing denominator df is twenty."""
        result = kenward_roger_test(self.fit, SOWING)
        self.assertEqual(result.numerator_df, 4)
        self.assertAlmostEqual(result.denominator_df, 20.0, delta=2e-9)
        self.assertAlmostEqual(result.scaling, 1.0, delta=1e-10)

    def test_split_plot_statistics_equal_the_anova_f(self):
        """Split plot statistics equal the anova f."""
        f_harvest, f_sow = split_plot_anova(self.y, self.cells)
        harvest = kenward_roger_test(self.fit, HARVEST)
        sowing = kenward_roger_test(self.fit, SOWING)
        self.assertAlmostEqual(harvest.scaled_statistic / f_harvest, 1.0, delta=1e-5)
        self.assertAlmostEqual(sowing.scaled_statistic / f_sow, 1.0, delta=1e-5)
        self.assertAlmostEqual(harvest.p_value / f_sf(f_harvest, 1, 2), 1.0, delta=1e-4)
        self.assertAlmostEqual(sowing.p_value / f_sf(f_sow, 4, 20), 1.0, delta=1e-4)

    def test_split_plot_agrees_with_satterthwaite(self):
        """Split plot agrees with satterthwaite."""
        harvest = kenward_roger_test(self.fit, HARVEST)
        sowing = kenward_roger_test(self.fit, SOWING[:1])
        self.assertAlmostEqual(
            harvest.denominator_df / self.fit.degrees_of_freedom[7], 1.0, delta=1e-5
        )
        self.assertAlmostEqual(
            sowing.denominator_df / self.fit.degrees_of_freedom[3], 1.0, delta=1e-5
        )

    def test_dependent_rows_are_replaced_by_a_full_rank_matrix(self):
        """Dependent rows are replaced by a full rank matrix."""
        row = [0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0]
        flipped = [-v for v in row]
        single = kenward_roger_test(self.fit, row)
        pair = kenward_roger_test(self.fit, [row, flipped])
        self.assertEqual(pair.numerator_df, 1)
        self.assertAlmostEqual(pair.statistic, single.statistic, delta=1e-12)
        self.assertAlmostEqual(pair.denominator_df, single.denominator_df, delta=1e-9)

    def test_hypothesized_value_shifts_the_contrast(self):
        """Hypothesized value shifts the contrast."""
        at_estimate = kenward_roger_test(
            self.fit, HARVEST, beta_h=list(self.fit.coefficients)
        )
        self.assertAlmostEqual(at_estimate.statistic, 0.0, delta=1e-24)
        shifted = [0.0] * 7 + [self.fit.coefficients[7] - 0.5]
        hypothesis = kenward_roger_test(self.fit, HARVEST, beta_h=shifted)
        error = math.sqrt(hypothesis.adjusted_covariance[7][7])
        self.assertAlmostEqual(hypothesis.statistic, (0.5 / error) ** 2, delta=1e-10)


class UnbalancedSplitPlotTests(unittest.TestCase):
    """Unbalanced variant of Section 6.8: KR differs from but tracks Satterthwaite."""

    @classmethod
    def setUpClass(cls):
        """Fit the shared model once."""
        rows, y, groups, _ = beets(5, drop=True)
        cls.fit = fit_linear_mixed_model(rows, y, random_effect(groups))
        cls.contrast = [0.0, 0.0, 0.0, 1.0, -1.0, 0.0, 0.0, 0.0]

    def test_unbalanced_df_is_close_to_satterthwaite_but_not_equal(self):
        """Unbalanced df is close to satterthwaite but not equal."""
        result = kenward_roger_test(self.fit, self.contrast)
        satterthwaite = self.fit.test_contrast(self.contrast).degrees_of_freedom
        self.assertFalse(
            math.isclose(result.denominator_df, satterthwaite, rel_tol=1e-6)
        )
        self.assertAlmostEqual(result.denominator_df / satterthwaite, 1.0, delta=0.02)

    def test_unbalanced_f_is_close_to_the_squared_t(self):
        """Unbalanced f is close to the squared t."""
        result = kenward_roger_test(self.fit, self.contrast)
        t = self.fit.test_contrast(self.contrast).statistic
        self.assertAlmostEqual(result.statistic / t**2, 1.0, delta=0.05)
        self.assertGreater(
            result.adjusted_covariance[3][3], self.fit.covariance[3][3] * 0.999
        )

    def test_unbalanced_p_value_matches_the_reference_distribution(self):
        """Unbalanced p value matches the reference distribution."""
        result = kenward_roger_test(self.fit, self.contrast)
        reference = f_sf(result.scaled_statistic, 1, result.denominator_df)
        self.assertAlmostEqual(result.p_value, reference, delta=1e-15)


class OneWayClosedFormTests(unittest.TestCase):
    """Balanced one-way model: closed forms of the REML estimators."""

    @classmethod
    def setUpClass(cls):
        """Fit the shared model once."""
        cls.a, cls.m = 6, 4
        rng = random.Random(11)
        groups, y = [], []
        for i in range(cls.a):
            effect = rng.gauss(0.0, 1.5)
            for _ in range(cls.m):
                groups.append(i)
                y.append(10.0 + effect + rng.gauss(0.0, 1.0))
        cls.fit = fit_linear_mixed_model(
            [[1.0]] * (cls.a * cls.m), y, random_effect(groups)
        )

    def test_information_covariance_matches_anova_variances(self):
        """Information covariance matches anova variances."""
        fit, a, m = self.fit, self.a, self.m
        s2 = fit.residual_variance
        sb = fit.variance_components[0].covariance[0][0]
        var_error = 2.0 * s2**2 / (a * (m - 1))
        var_between = (2.0 * (s2 + m * sb) ** 2 / (a - 1) + var_error) / m**2
        covariance = -var_error / m
        w = _kr_quantities(fit).w
        self.assertAlmostEqual(w[0][0] / var_between, 1.0, delta=1e-8)
        self.assertAlmostEqual(w[0][1] / covariance, 1.0, delta=1e-8)
        self.assertAlmostEqual(w[1][1] / var_error, 1.0, delta=1e-8)

    def test_adjusted_covariance_equals_the_unadjusted_one(self):
        """Adjusted covariance equals the unadjusted one."""
        adjusted = kenward_roger_covariance(self.fit)
        self.assertAlmostEqual(
            adjusted[0][0] / self.fit.covariance[0][0], 1.0, delta=1e-9
        )

    def test_denominator_df_is_the_group_df(self):
        """Denominator df is the group df."""
        result = kenward_roger_test(self.fit, [1.0])
        self.assertAlmostEqual(result.denominator_df, self.a - 1.0, delta=1e-9)
        self.assertAlmostEqual(result.scaling, 1.0, delta=1e-10)
        t = self.fit.test_contrast([1.0]).statistic
        self.assertAlmostEqual(result.statistic / t**2, 1.0, delta=1e-9)


class HotellingTests(unittest.TestCase):
    """Balanced random-coefficient design: KR reproduces Hotelling's T^2."""

    @classmethod
    def setUpClass(cls):
        """Fit the shared model once."""
        cls.a = 12
        cls.times = [0.0, 1.0, 2.0, 3.0]
        rng = random.Random(5)
        rows, y, groups, slope = [], [], [], []
        for i in range(cls.a):
            intercept = rng.gauss(0.0, 1.0)
            gradient = rng.gauss(0.0, 0.8) + 0.3 * intercept
            for t in cls.times:
                rows.append([1.0, t])
                slope.append(t)
                groups.append(i)
                y.append(2.0 + 0.5 * t + intercept + gradient * t + rng.gauss(0.0, 0.3))
        cls.y = y
        cls.fit = fit_linear_mixed_model(
            rows, y, random_effect(groups, slopes={"t": slope})
        )

    def hotelling_f(self):
        """Return Hotelling's F from the per-group least-squares fits."""
        a, times, y = self.a, self.times, self.y
        n = len(times)
        st = math.fsum(times)
        stt = math.fsum(t * t for t in times)
        det = n * stt - st * st
        estimates = []
        for i in range(a):
            block = y[i * n : (i + 1) * n]
            sy = math.fsum(block)
            sty = math.fsum(t * v for t, v in zip(times, block, strict=True))
            estimates.append(((stt * sy - st * sty) / det, (n * sty - st * sy) / det))
        mean = [math.fsum(b[k] for b in estimates) / a for k in range(2)]
        s = [
            [
                math.fsum((b[i] - mean[i]) * (b[j] - mean[j]) for b in estimates)
                / (a - 1)
                for j in range(2)
            ]
            for i in range(2)
        ]
        det_s = s[0][0] * s[1][1] - s[0][1] ** 2
        inverse = [
            [s[1][1] / det_s, -s[0][1] / det_s],
            [-s[1][0] / det_s, s[0][0] / det_s],
        ]
        t2 = a * math.fsum(
            mean[i] * inverse[i][j] * mean[j] for i in range(2) for j in range(2)
        )
        return (a - 2) / (2 * (a - 1)) * t2

    def test_joint_test_equals_hotelling(self):
        """Joint test equals hotelling."""
        result = kenward_roger_test(self.fit, [[1.0, 0.0], [0.0, 1.0]])
        self.assertEqual(result.numerator_df, 2)
        self.assertAlmostEqual(result.denominator_df, self.a - 2.0, delta=1e-9)
        expected = self.hotelling_f()
        self.assertAlmostEqual(result.scaled_statistic / expected, 1.0, delta=1e-6)
        self.assertAlmostEqual(
            result.p_value / f_sf(expected, 2, self.a - 2), 1.0, delta=1e-4
        )

    def test_adjusted_covariance_is_unbiased_here(self):
        """Adjusted covariance is unbiased here."""
        phi = _kr_quantities(self.fit).phi
        adjusted = kenward_roger_covariance(self.fit)
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(adjusted[i][j], phi[i][j], delta=1e-12)

    def test_single_coefficient_has_group_df(self):
        """Single coefficient has group df."""
        result = kenward_roger_test(self.fit, [0.0, 1.0])
        self.assertAlmostEqual(result.denominator_df, self.a - 1.0, delta=1e-6)


class RefusalTests(unittest.TestCase):
    """The adjustment is refused where it is not defined."""

    def test_ml_fit_is_refused(self):
        """Ml fit is refused."""
        rows, y, groups, _ = beets(3)
        fit = fit_linear_mixed_model(rows, y, random_effect(groups), method="ML")
        with self.assertRaisesRegex(ValueError, "REML"):
            kenward_roger_test(fit, HARVEST)
        with self.assertRaisesRegex(ValueError, "REML"):
            kenward_roger_covariance(fit)

    def test_boundary_fit_is_refused(self):
        """Boundary fit is refused."""
        rng = random.Random(2)
        groups = [i // 3 for i in range(18)]
        y = [rng.gauss(0.0, 1.0) for _ in groups]
        fit = fit_linear_mixed_model([[1.0]] * 18, y, random_effect(groups))
        if not fit.singular:
            self.skipTest("seed no longer gives a boundary fit")
        with self.assertRaisesRegex(ValueError, "boundary"):
            kenward_roger_test(fit, [1.0])

    def test_bad_restriction_is_refused(self):
        """Bad restriction is refused."""
        rows, y, groups, _ = beets(3)
        fit = fit_linear_mixed_model(rows, y, random_effect(groups))
        with self.assertRaisesRegex(ValueError, "one weight"):
            kenward_roger_test(fit, [1.0, 0.0])
        with self.assertRaisesRegex(ValueError, "nonzero"):
            kenward_roger_test(fit, [0.0] * 8)
        with self.assertRaisesRegex(ValueError, "beta_h"):
            kenward_roger_test(fit, HARVEST, beta_h=[0.0])


if __name__ == "__main__":
    unittest.main()
