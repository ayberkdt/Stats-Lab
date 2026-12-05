"""Tests for the delta-adjustment sensitivity of a mean to MNAR values.

The roadmap (``09_DATA_ACQUISITION_QUALITY_PROVENANCE.md``, C3) asks for a
sensitivity analysis for MNAR but stores no numeric fixture for it, so the
oracles are closed forms recomputed here:

* the pooled mean moves by exactly ``delta k / n`` [EQ-MEAS-QC-013];
* the completed-data variance moves by
  ``(2 delta S1 + delta^2 k (n - k) / n) / (n (n - 1))`` with
  ``S1 = sum over the imputed values of (y - ybar)``;
* with identical imputations the between-imputation variance is zero, the
  tipping equation ``(a + c delta)^2 = z^2 SS(delta) / (n (n - 1))`` is a
  quadratic in ``delta`` and its roots are computed directly
  [EQ-MEAS-QC-014].

Monte Carlo is used once, as a seeded independent check of the reference
imputer within a few standard errors.

References:
    [REF-RUBIN-1987], [EQ-MEAS-QC-010], [EQ-MEAS-QC-013],
    [EQ-MEAS-QC-014].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement import (
    MeanConclusion,
    delta_adjusted_estimate,
    delta_analysis,
    delta_sensitivity,
    normal_imputations,
    rubin_pool,
    tipping_point,
)
from uncertis.stats.distributions import StudentT

OBSERVED = [10.2, 9.8, 10.5, 10.1, 9.9, 10.4, 10.0, 10.3, 9.7, 10.6, 10.2, 10.1]
IMPUTED = [
    [10.0, 10.3, 9.9, 10.6],
    [10.4, 10.1, 10.2, 9.8],
    [9.9, 10.5, 10.0, 10.2],
    [10.3, 9.7, 10.6, 10.1],
    [10.1, 10.2, 10.4, 10.0],
]


def completed_sums(imp: list[float], delta: float) -> tuple[float, float, float]:
    """Return ``(Q, SS, S1)`` of one completed data set at ``delta = 0``.

    Args:
        imp: One imputation vector.
        delta: Unused shift; present so callers read as ``delta`` stays 0.

    Returns:
        Mean, sum of squares about the mean and ``S1``, the sum over the
        imputed values of ``y - ybar``.

    References:
        [EQ-MEAS-QC-013].

    """
    full = OBSERVED + [v + delta for v in imp]
    n = len(full)
    q = math.fsum(full) / n
    ss = math.fsum((v - q) ** 2 for v in full)
    s1 = math.fsum(v - q for v in imp)
    return q, ss, s1


class DeltaAdjustmentTests(unittest.TestCase):
    """Closed-form behaviour of the shifted, pooled estimate."""

    def test_delta_zero_equals_rubin_pool_of_completed_data(self) -> None:
        """At zero shift the estimate is rubin_pool of the completed data.

        References:
            [EQ-MEAS-QC-010], [EQ-MEAS-QC-013].

        """
        n = len(OBSERVED) + len(IMPUTED[0])
        q = [completed_sums(m, 0.0)[0] for m in IMPUTED]
        u = [completed_sums(m, 0.0)[1] / (n - 1) / n for m in IMPUTED]
        expected = rubin_pool(q, u, complete_data_df=n - 1)
        got = delta_adjusted_estimate(OBSERVED, IMPUTED, 0.0)
        self.assertEqual(got, expected)

    def test_pooled_mean_moves_by_delta_k_over_n(self) -> None:
        """``Q(delta) = Q(0) + delta k / n`` to relative 1e-12.

        References:
            [EQ-MEAS-QC-013].

        """
        k, n = len(IMPUTED[0]), len(OBSERVED) + len(IMPUTED[0])
        q0 = delta_adjusted_estimate(OBSERVED, IMPUTED, 0.0).estimate
        for delta in (-2.0, -0.35, 0.5, 3.0):
            got = delta_adjusted_estimate(OBSERVED, IMPUTED, delta).estimate
            self.assertAlmostEqual(got / (q0 + delta * k / n), 1.0, delta=1e-12)

    def test_within_variance_closed_form_and_between_unchanged(self) -> None:
        """``U_l`` follows the quadratic in ``delta``; ``B`` does not change.

        References:
            [EQ-MEAS-QC-013], [EQ-MEAS-QC-010].

        """
        k, n = len(IMPUTED[0]), len(OBSERVED) + len(IMPUTED[0])
        b0 = delta_adjusted_estimate(OBSERVED, IMPUTED, 0.0).between
        for delta in (-1.5, 0.7, 2.0):
            u = []
            for m in IMPUTED:
                _, ss, s1 = completed_sums(m, 0.0)
                ss_delta = ss + 2.0 * delta * s1 + delta**2 * k * (n - k) / n
                u.append(ss_delta / (n - 1) / n)
            pooled = delta_adjusted_estimate(OBSERVED, IMPUTED, delta)
            self.assertAlmostEqual(
                pooled.within / (math.fsum(u) / len(u)), 1.0, delta=1e-12
            )
            self.assertAlmostEqual(pooled.between / b0, 1.0, delta=1e-12)

    def test_sensitivity_table_is_ordered_and_monotone(self) -> None:
        """The table follows the grid and the estimate rises with delta.

        References:
            [EQ-MEAS-QC-013], [EQ-MEAS-QC-014]. No mathematical equation is
            evaluated.

        """
        grid = [-1.0, -0.5, 0.0, 0.5, 1.0]
        table = delta_sensitivity(
            OBSERVED, IMPUTED, grid, MeanConclusion(9.5, 0.05, "greater")
        )
        self.assertEqual([r.delta for r in table], grid)
        est = [r.pooled.estimate for r in table]
        self.assertEqual(est, sorted(est))
        for r in table:
            self.assertAlmostEqual(
                r.upper - r.pooled.estimate, r.pooled.estimate - r.lower, places=12
            )

    def test_input_validation(self) -> None:
        """Too few values, ragged or non-finite imputations are refused.

        References:
            [EQ-MEAS-QC-013]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            delta_adjusted_estimate([1.0], IMPUTED, 0.0)
        with self.assertRaises(ValueError):
            delta_adjusted_estimate(OBSERVED, IMPUTED[:1], 0.0)
        with self.assertRaises(ValueError):
            delta_adjusted_estimate(OBSERVED, [[1.0, 2.0], [1.0]], 0.0)
        with self.assertRaises(ValueError):
            delta_adjusted_estimate(OBSERVED, [[], []], 0.0)
        with self.assertRaises(ValueError):
            delta_adjusted_estimate(OBSERVED, IMPUTED, math.nan)
        with self.assertRaises(ValueError):
            delta_sensitivity(OBSERVED, IMPUTED, [], MeanConclusion(0.0))
        with self.assertRaises(ValueError):
            MeanConclusion(0.0, alpha=1.0)
        with self.assertRaises(ValueError):
            MeanConclusion(0.0, direction="up")


class TippingPointTests(unittest.TestCase):
    """The delta at which a declared conclusion changes."""

    def test_closed_form_quadratic_with_identical_imputations(self) -> None:
        """With ``B = 0`` the tipping delta is a root of a quadratic.

        Identical imputations give gamma = 0, so the Barnard-Rubin degrees of
        freedom are ``(nu + 1) / (nu + 3) nu`` with ``nu = n - 1``, and
        ``T = SS(delta) / (n (n - 1))``; the downward tipping
        point of the one-sided claim ``mu > null`` is the root nearest zero
        with ``a + c delta > 0``.

        References:
            [EQ-MEAS-QC-014], [EQ-MEAS-QC-013].

        """
        imp = [10.0, 10.3, 9.9, 10.6]
        imputations = [imp, list(imp), list(imp)]
        null = 9.9
        conclusion = MeanConclusion(null, 0.05, "greater")
        n, k = len(OBSERVED) + len(imp), len(imp)
        q0, ss0, s1 = completed_sums(imp, 0.0)
        nu_com = n - 1
        nu = (nu_com + 1.0) / (nu_com + 3.0) * nu_com  # B = 0: gamma = 0
        z = StudentT(nu).quantile(0.95)
        d = n * (n - 1)
        a, c, v = q0 - null, k / n, k * (n - k) / n
        qa = c * c - z * z * v / d
        qb = 2.0 * a * c - 2.0 * z * z * s1 / d
        qc = a * a - z * z * ss0 / d
        disc = math.sqrt(qb * qb - 4.0 * qa * qc)
        roots = [(-qb + disc) / (2 * qa), (-qb - disc) / (2 * qa)]
        valid = [r for r in roots if r < 0.0 and a + c * r > 0.0]
        self.assertEqual(len(valid), 1)
        tip = tipping_point(OBSERVED, imputations, conclusion, tolerance=1e-13)
        self.assertTrue(tip.found)
        self.assertTrue(tip.concludes_at_zero)
        self.assertEqual(tip.direction, -1)
        assert tip.delta is not None
        self.assertAlmostEqual(tip.delta / valid[0], 1.0, delta=1e-9)

    def test_margin_changes_sign_at_the_tipping_point(self) -> None:
        """Just inside the tipping delta the claim holds, just outside it fails.

        References:
            [EQ-MEAS-QC-014].

        """
        for direction_name, null in (
            ("greater", 9.9),
            ("less", 10.4),
            ("two-sided", 9.9),
        ):
            conclusion = MeanConclusion(null, 0.05, direction_name)
            tip = tipping_point(OBSERVED, IMPUTED, conclusion)
            self.assertTrue(tip.found, direction_name)
            assert tip.delta is not None
            self.assertAlmostEqual(tip.margin_at_tipping or 0.0, 0.0, delta=1e-8)
            inside = delta_analysis(OBSERVED, IMPUTED, 0.9 * tip.delta, conclusion)
            outside = delta_analysis(OBSERVED, IMPUTED, 1.1 * tip.delta, conclusion)
            self.assertEqual(inside.concludes, tip.concludes_at_zero)
            self.assertNotEqual(outside.concludes, tip.concludes_at_zero)

    def test_claim_that_fails_under_mar_tips_the_other_way(self) -> None:
        """A claim not supported at zero becomes supported at a positive delta.

        References:
            [EQ-MEAS-QC-014].

        """
        conclusion = MeanConclusion(10.3, 0.05, "greater")
        tip = tipping_point(OBSERVED, IMPUTED, conclusion)
        self.assertFalse(tip.concludes_at_zero)
        self.assertEqual(tip.direction, 1)
        self.assertTrue(tip.found)
        assert tip.delta is not None
        self.assertGreater(tip.delta, 0.0)
        self.assertTrue(
            delta_analysis(OBSERVED, IMPUTED, tip.delta * 1.05, conclusion).concludes
        )

    def test_not_found_within_a_short_range(self) -> None:
        """A range too short to reach the tipping point reports not found.

        References:
            [EQ-MEAS-QC-014]. No mathematical equation is evaluated.

        """
        conclusion = MeanConclusion(9.9, 0.05, "greater")
        tip = tipping_point(OBSERVED, IMPUTED, conclusion, max_abs_delta=0.05)
        self.assertFalse(tip.found)
        self.assertIsNone(tip.delta)
        self.assertEqual(tip.searched_to, 0.05)

    def test_forced_direction_and_validation(self) -> None:
        """Searching the wrong side finds nothing; bad arguments are refused.

        References:
            [EQ-MEAS-QC-014]. No mathematical equation is evaluated.

        """
        conclusion = MeanConclusion(9.9, 0.05, "greater")
        up = tipping_point(
            OBSERVED, IMPUTED, conclusion, direction=1, max_abs_delta=20.0
        )
        self.assertFalse(up.found)
        with self.assertRaises(ValueError):
            tipping_point(OBSERVED, IMPUTED, conclusion, direction=2)
        with self.assertRaises(ValueError):
            tipping_point(OBSERVED, IMPUTED, conclusion, grid=1)
        with self.assertRaises(ValueError):
            tipping_point(OBSERVED, IMPUTED, conclusion, max_abs_delta=-1.0)


class ReferenceImputerTests(unittest.TestCase):
    """The normal reference imputer."""

    def test_determinism_and_shape(self) -> None:
        """Same seed, same draws; shapes follow the request.

        References:
            [EQ-MEAS-QC-013]. No mathematical equation is evaluated.

        """
        a = normal_imputations(OBSERVED, 4, 6, 99)
        self.assertEqual(a, normal_imputations(OBSERVED, 4, 6, 99))
        self.assertNotEqual(a, normal_imputations(OBSERVED, 4, 6, 100))
        self.assertEqual((len(a), len(a[0])), (6, 4))
        with self.assertRaises(ValueError):
            normal_imputations(OBSERVED, 0, 6, 1)
        with self.assertRaises(ValueError):
            normal_imputations([1.0, 1.0, 1.0], 2, 3, 1)

    def test_imputed_mean_matches_observed_mean_within_mc_error(self) -> None:
        """Seeded Monte Carlo: the imputed grand mean agrees within 4 s.e.

        An independent check of the sampler: the posterior-predictive mean
        of a missing value equals the observed mean.

        References:
            [REF-RUBIN-1987], [EQ-MEAS-QC-013].

        """
        m = 4000
        draws = normal_imputations(OBSERVED, 1, m, 5)
        values = [d[0] for d in draws]
        mean = math.fsum(values) / m
        sd = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (m - 1))
        obs_mean = math.fsum(OBSERVED) / len(OBSERVED)
        self.assertLess(abs(mean - obs_mean), 4.0 * sd / math.sqrt(m))

    def test_mar_pooled_estimate_is_near_observed_mean(self) -> None:
        """At delta = 0 the pooled mean stays close to the observed mean.

        References:
            [EQ-MEAS-QC-013].

        """
        imps = normal_imputations(OBSERVED, 4, 200, 17)
        pooled = delta_adjusted_estimate(OBSERVED, imps, 0.0)
        self.assertLess(abs(pooled.estimate - math.fsum(OBSERVED) / 12), 0.05)
        self.assertGreater(pooled.missing_information, 0.0)


if __name__ == "__main__":
    unittest.main()
