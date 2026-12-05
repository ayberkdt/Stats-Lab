"""Tests for random slopes and unequal arm variances in the mixed-model power.

No fixture of the roadmap covers this extension (the generalised least squares
Wald test with a random intercept and slope is derived here), so every
expected number comes from a route recomputed in this file:

- the information matrix and the contrast variance against the inverse of the
  dense covariance matrix of each cluster and of the whole data set (block
  diagonal, inverted by the Cholesky routine of ``uncertis.numerics.linalg``), with
  unequal arm variances, correlated intercept and slope, and clusters that
  lost their last visits;
- equality with ``unbalanced_contrast_variance``,
  ``unbalanced_known_variance_power`` and, for the same seed,
  ``simulate_unbalanced_mixed_power`` when the slope variance is zero;
- the exact power formula recomputed from the dense standard error, the size
  at effect zero, and a swap of the arm labels;
- seeded size, power, mean estimate and variance of the estimate within four
  Monte Carlo standard errors, with and without a missing-at-random dropout.
"""

from __future__ import annotations

import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    ArmVariance,
    MarDropout,
    random_slope_contrast_variance,
    random_slope_information,
    random_slope_known_variance_power,
    simulate_random_slope_power,
    simulate_unbalanced_mixed_power,
    unbalanced_contrast_variance,
    unbalanced_known_variance_power,
)
from uncertis.numerics.linalg import inverse_spd

REL = 1e-12
CONTROL = ArmVariance(0.9, 1.2, 0.5, 0.4)
TREATED = ArmVariance(1.4, 0.8, 0.7, -0.3)
SIZES_C = [3, 5, 4, 2, 6]
SIZES_T = [4, 4, 5, 3, 6, 2]


def close(a: float, b: float, rel: float = REL) -> bool:
    """Return whether ``a`` and ``b`` agree to a relative tolerance."""
    return abs(a - b) <= rel * max(1.0, abs(a), abs(b))


def cluster_covariance(visits: list[int], arm: ArmVariance) -> list[list[float]]:
    """Return ``sw^2 I + Z G Z'`` of one cluster built entry by entry."""
    g = arm.covariance()
    n = len(visits)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            zi = (1.0, float(visits[i]))
            zj = (1.0, float(visits[j]))
            out[i][j] = sum(zi[a] * g[a][b] * zj[b] for a in range(2) for b in range(2))
        out[i][i] += arm.sigma_within**2
    return out


def design_rows(arm: int, visits: list[int]) -> list[tuple[float, float, float]]:
    """Return the rows ``(1, arm, visit)``."""
    return [(1.0, float(arm), float(v)) for v in visits]


def dense_information(
    clusters: list[tuple[int, list[int]]], arms: tuple[ArmVariance, ArmVariance]
) -> list[list[float]]:
    """Return ``X' V^-1 X`` from the dense inverse of each cluster covariance."""
    total = [[0.0] * 3 for _ in range(3)]
    for arm, visits in clusters:
        inv = inverse_spd(tuple(map(tuple, cluster_covariance(visits, arms[arm]))))
        rows = design_rows(arm, visits)
        n = len(rows)
        for i in range(3):
            for j in range(3):
                total[i][j] += sum(
                    rows[a][i] * inv[a][b] * rows[b][j]
                    for a in range(n)
                    for b in range(n)
                )
    return total


def whole_matrix_variance(
    clusters: list[tuple[int, list[int]]], arms: tuple[ArmVariance, ArmVariance]
) -> float:
    """Return the contrast variance from one block-diagonal covariance matrix."""
    sizes = [len(v) for _, v in clusters]
    big = sum(sizes)
    cov = [[0.0] * big for _ in range(big)]
    rows: list[tuple[float, float, float]] = []
    start = 0
    for arm, visits in clusters:
        block = cluster_covariance(visits, arms[arm])
        for i, row in enumerate(block):
            for j, v in enumerate(row):
                cov[start + i][start + j] = v
        rows.extend(design_rows(arm, visits))
        start += len(visits)
    inv = inverse_spd(tuple(map(tuple, cov)))
    info = [
        [
            sum(
                rows[a][i] * inv[a][b] * rows[b][j]
                for a in range(big)
                for b in range(big)
            )
            for j in range(3)
        ]
        for i in range(3)
    ]
    return inverse_spd(tuple(map(tuple, info)))[1][1]


def complete(sc: list[int], st: list[int]) -> list[tuple[int, list[int]]]:
    """Return the clusters of a complete design."""
    return [(0, list(range(n))) for n in sc] + [(1, list(range(n))) for n in st]


class RandomSlopeAlgebra(unittest.TestCase):
    """Information, variance and exact power."""

    def test_information_against_dense_cluster_covariance(self) -> None:
        """The Woodbury information equals the dense one (1e-11)."""
        rng = random.Random(2)
        clusters = complete(SIZES_C, SIZES_T)
        clusters += [(0, [0, 1]), (1, [0, 1, 2]), (0, [0]), (1, [0])]
        rng.shuffle(clusters)
        for arms in ((CONTROL, TREATED), (CONTROL, CONTROL), (TREATED, TREATED)):
            fast = random_slope_information(clusters, arms[0], arms[1])
            slow = dense_information(clusters, arms)
            for i in range(3):
                for j in range(3):
                    self.assertTrue(close(fast[i][j], slow[i][j], 1e-11))

    def test_variance_against_the_whole_block_diagonal_matrix(self) -> None:
        """The contrast variance equals the one from the full N x N inverse."""
        sc, st = [3, 2, 4], [2, 4, 3]
        for arms in ((CONTROL, TREATED), (CONTROL, CONTROL)):
            fast = random_slope_contrast_variance(sc, st, arms[0], arms[1])
            slow = whole_matrix_variance(complete(sc, st), arms)
            self.assertTrue(close(fast, slow, 1e-11))
        incomplete = [
            (0, [0, 1, 2]),
            (0, [0, 1]),
            (1, [0, 1, 2, 3]),
            (1, [0, 1, 2]),
            (0, [0, 1, 2, 3]),
            (1, [0, 1]),
        ]
        fast_info = random_slope_information(incomplete, CONTROL, TREATED)
        slow = whole_matrix_variance(incomplete, (CONTROL, TREATED))
        fast = inverse_spd(fast_info)[1][1]
        self.assertTrue(close(fast, slow, 1e-11))

    def test_equal_to_the_random_intercept_result_without_slope(self) -> None:
        """With zero slope variance the earlier variance and power are recovered."""
        for sb, sw in ((1.0, 1.0), (0.0, 0.7), (1.8, 0.4)):
            for rho in (0.0, 0.6):
                arm = ArmVariance(sb, sw, 0.0, rho)
                new = random_slope_contrast_variance(SIZES_C, SIZES_T, arm)
                old = unbalanced_contrast_variance(SIZES_C, SIZES_T, sb, sw)
                self.assertTrue(close(new, old))
                p_new = random_slope_known_variance_power(
                    SIZES_C, SIZES_T, arm, None, 0.8, alpha=0.1
                )
                p_old = unbalanced_known_variance_power(
                    SIZES_C, SIZES_T, sb, sw, 0.8, alpha=0.1
                )
                self.assertTrue(close(p_new, p_old))

    def test_exact_power_from_the_dense_standard_error(self) -> None:
        """Power equals Phi(delta/s - z) + Phi(-delta/s - z) at 1e-11."""
        arms = (CONTROL, TREATED)
        se = math.sqrt(whole_matrix_variance(complete(SIZES_C, SIZES_T), arms))
        normal = NormalDist()
        z = normal.inv_cdf(0.975)
        for delta in (0.0, 0.5, 1.3):
            want = normal.cdf(delta / se - z) + normal.cdf(-delta / se - z)
            got = random_slope_known_variance_power(
                SIZES_C, SIZES_T, CONTROL, TREATED, delta
            )
            self.assertTrue(close(got, want, 1e-11))
        size = random_slope_known_variance_power(
            SIZES_C, SIZES_T, CONTROL, TREATED, 0.0
        )
        self.assertTrue(close(size, 0.05))

    def test_swapping_the_arm_labels_keeps_the_variance(self) -> None:
        """Relabelling the arms with their designs leaves the variance."""
        a = random_slope_contrast_variance(SIZES_C, SIZES_T, CONTROL, TREATED)
        b = random_slope_contrast_variance(SIZES_T, SIZES_C, TREATED, CONTROL)
        self.assertTrue(close(a, b))

    def test_variance_grows_with_the_slope_variance(self) -> None:
        """A larger slope or intercept variance in an arm raises the variance."""
        last = 0.0
        for ss in (0.0, 0.2, 0.5, 1.0):
            v = random_slope_contrast_variance(
                SIZES_C, SIZES_T, ArmVariance(0.8, 1.0, ss, 0.0)
            )
            self.assertGreater(v, last)
            last = v
        base = random_slope_contrast_variance(SIZES_C, SIZES_T, CONTROL, TREATED)
        wider = random_slope_contrast_variance(
            SIZES_C, SIZES_T, CONTROL, ArmVariance(2.4, 0.8, 0.7, -0.3)
        )
        self.assertGreater(wider, base)

    def test_validation(self) -> None:
        """Bad arguments raise ValueError."""
        with self.assertRaises(ValueError):
            ArmVariance(1.0, 0.0)
        with self.assertRaises(ValueError):
            ArmVariance(-1.0, 1.0)
        with self.assertRaises(ValueError):
            ArmVariance(1.0, 1.0, -0.1)
        with self.assertRaises(ValueError):
            ArmVariance(1.0, 1.0, 0.5, 1.5)
        with self.assertRaises(ValueError):
            random_slope_contrast_variance([2], [2, 2], CONTROL)
        with self.assertRaises(ValueError):
            random_slope_contrast_variance([1, 1], [1, 1], CONTROL)
        with self.assertRaises(ValueError):
            random_slope_contrast_variance([2, 2], [2, 2], "x")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            random_slope_information([(2, [0, 1])], CONTROL)
        with self.assertRaises(ValueError):
            simulate_random_slope_power(
                [2, 2], [2, 2], CONTROL, None, 1.0, replications=5
            )
        with self.assertRaises(ValueError):
            simulate_random_slope_power(
                [2, 2],
                [2, 2],
                CONTROL,
                None,
                1.0,
                dropout=0.3,  # type: ignore[arg-type]
            )


class RandomSlopeSimulation(unittest.TestCase):
    """Seeded simulations of the GLS Wald test."""

    def test_equal_to_the_random_intercept_simulation_for_the_same_seed(self) -> None:
        """Zero slope variance gives the earlier run (same draws and decisions)."""
        for dropout in (None, MarDropout(-1.0, 0.3, 0.2)):
            for sb, sw in ((1.0, 1.0), (0.0, 0.8)):
                new = simulate_random_slope_power(
                    SIZES_C,
                    SIZES_T,
                    ArmVariance(sb, sw),
                    None,
                    0.9,
                    trend=0.2,
                    dropout=dropout,
                    replications=120,
                    seed=13,
                )
                old = simulate_unbalanced_mixed_power(
                    SIZES_C,
                    SIZES_T,
                    sb,
                    sw,
                    0.9,
                    trend=0.2,
                    dropout=dropout,
                    analysis="known",
                    replications=120,
                    seed=13,
                )
                self.assertEqual(new.power.rejections, old.power.rejections)
                self.assertEqual(new.power.failures, old.power.failures)
                self.assertEqual(new.mean_observations, old.mean_observations)
                self.assertEqual(new.planned_observations, old.planned_observations)
                self.assertEqual(new.analysis, "known")
                self.assertTrue(close(new.mean_estimate, old.mean_estimate))
                self.assertTrue(close(new.estimate_mcse, old.estimate_mcse, 1e-10))

    def test_size_with_slopes_unequal_arms_and_dropout(self) -> None:
        """The simulated size is alpha within four standard errors."""
        for dropout in (None, MarDropout(-1.2, 0.4, 0.3)):
            run = simulate_random_slope_power(
                SIZES_C,
                SIZES_T,
                CONTROL,
                TREATED,
                0.0,
                trend=0.3,
                dropout=dropout,
                replications=1500,
                seed=31,
            )
            self.assertLessEqual(abs(run.power.power - 0.05), 4 * run.power.mcse)
            self.assertLessEqual(abs(run.mean_estimate), 4 * run.estimate_mcse)
        self.assertLess(run.mean_observations, run.planned_observations)

    def test_power_against_the_exact_value_and_the_estimate_variance(self) -> None:
        """Complete-data power, mean and variance match the closed forms."""
        effect = 1.1
        run = simulate_random_slope_power(
            SIZES_C,
            SIZES_T,
            CONTROL,
            TREATED,
            effect,
            trend=-0.2,
            replications=2000,
            seed=47,
        )
        exact = random_slope_known_variance_power(
            SIZES_C, SIZES_T, CONTROL, TREATED, effect
        )
        self.assertLessEqual(abs(run.power.power - exact), 4 * run.power.mcse)
        self.assertLessEqual(abs(run.mean_estimate - effect), 4 * run.estimate_mcse)
        reps = run.power.replications
        var_hat = run.estimate_mcse**2 * reps
        var = random_slope_contrast_variance(SIZES_C, SIZES_T, CONTROL, TREATED)
        self.assertLessEqual(abs(var_hat / var - 1.0), 4 * math.sqrt(2.0 / (reps - 1)))
        self.assertEqual(run.mean_observations, run.planned_observations)

    def test_unbiased_under_dropout_that_depends_on_observed_data(self) -> None:
        """Under MAR dropout the GLS estimate stays unbiased."""
        run = simulate_random_slope_power(
            SIZES_C,
            SIZES_T,
            CONTROL,
            TREATED,
            0.7,
            dropout=MarDropout(-1.0, 0.6, 0.4),
            replications=1500,
            seed=59,
        )
        self.assertLessEqual(abs(run.mean_estimate - 0.7), 4 * run.estimate_mcse)
        self.assertLess(run.mean_observations, run.planned_observations)

    def test_treated_none_equals_explicit_copy(self) -> None:
        """Passing no treated components equals passing the control ones."""
        a = simulate_random_slope_power(
            SIZES_C, SIZES_T, CONTROL, None, 0.5, replications=40, seed=1
        )
        b = simulate_random_slope_power(
            SIZES_C, SIZES_T, CONTROL, CONTROL, 0.5, replications=40, seed=1
        )
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
