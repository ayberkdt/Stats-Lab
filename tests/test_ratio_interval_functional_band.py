"""Score interval for a ratio of proportions and simultaneous mean bands.

No roadmap fixture covers this package and no source read prints either
procedure, so the oracles are independent routes written in this file, named
without the ``FX-`` prefix:

- RINT-INV: the statistic equals plus and minus the critical value at the two
  ends, and a geometric grid of ratios is inside the interval exactly when
  ``|z| <= z_crit``;
- RINT-TEST: the one-sided noninferiority test of
  ``measurement.noninferiority_ratio`` rejects just beyond each end;
- RINT-SWAP: swapping the groups gives the reciprocal interval;
- RINT-HAND: a 1 x 1 table solved by hand (lower end ``2 / z_crit^2``);
- RINT-ZERO: the zero-count tables;
- RINT-EXACT: exact coverage by a second enumeration with ``math.comb``;
- RINT-SIM: seeded simulation against the exact coverage within MCSE;
- BAND-SE: the mean and the standard error against direct formulas;
- BAND-ONE and BAND-INDEP: the Gaussian maximum against the normal quantile
  for one grid point and against ``Phi^-1((1 + sqrt(level)) / 2)`` for two
  independent grid points;
- BAND-DUP and BAND-AFFINE: invariances of the constant;
- BAND-COVER: seeded coverage of the whole mean curve within MCSE, with the
  pointwise band below and the Bonferroni band above.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    ratio_interval_coverage,
    ratio_noninferiority_test,
    ratio_score_interval,
    ratio_score_statistic,
    simultaneous_mean_band,
)
from uncertis.stats.distributions import Normal

NORMAL = Normal(0.0, 1.0)
Z975 = float(NORMAL.quantile(0.975))

TABLES = [
    (10, 40, 5, 40),
    (20, 20, 10, 20),
    (20, 20, 20, 20),
    (1, 10, 9, 10),
    (10, 10, 1, 10),
    (3, 15, 7, 25),
    (12, 12, 12, 30),
    (1, 1, 1, 1),
    (45, 100, 30, 80),
]


class RatioIntervalTest(unittest.TestCase):
    """Checks of the score interval of a ratio of proportions."""

    def test_rint_inv_statistic_at_the_ends(self) -> None:
        """RINT-INV: the statistic is +-z_crit at the ends."""
        for t in TABLES:
            iv = ratio_score_interval(*t)
            self.assertAlmostEqual(iv.critical_value, Z975, places=12)
            self.assertAlmostEqual(
                ratio_score_statistic(*t, iv.lower), Z975, delta=1e-9, msg=str(t)
            )
            self.assertAlmostEqual(
                ratio_score_statistic(*t, iv.upper), -Z975, delta=1e-9, msg=str(t)
            )
            self.assertAlmostEqual(iv.statistic_lower, Z975, delta=1e-9)
            self.assertAlmostEqual(iv.statistic_upper, -Z975, delta=1e-9)
            self.assertLessEqual(iv.lower, iv.estimate)
            self.assertLessEqual(iv.estimate, iv.upper)

    def test_rint_inv_grid_membership(self) -> None:
        """RINT-INV: a geometric grid is inside iff |z| <= z_crit."""
        for t in TABLES:
            iv = ratio_score_interval(*t, level=0.9)
            zc = iv.critical_value
            for k in range(-90, 91):
                theta = 2.0 ** (k / 6.0)
                if abs(theta / iv.lower - 1) < 1e-6 or abs(theta / iv.upper - 1) < 1e-6:
                    continue
                inside = iv.lower < theta < iv.upper
                z = ratio_score_statistic(*t, theta)
                self.assertEqual(abs(z) <= zc, inside, msg=f"{t} {theta}")

    def test_rint_inv_statistic_decreases(self) -> None:
        """RINT-INV: the statistic is monotone in the ratio on 60 tables."""
        rng = random.Random(5)
        for _ in range(60):
            n1, n2 = rng.randint(1, 30), rng.randint(1, 30)
            x1, x2 = rng.randint(0, n1), rng.randint(0, n2)
            prev = math.inf
            for k in range(-60, 61):
                z = ratio_score_statistic(x1, n1, x2, n2, 2.0 ** (k / 6.0))
                self.assertLessEqual(z, prev + 1e-12)
                prev = z

    def test_rint_test_rejects_beyond_the_ends(self) -> None:
        """RINT-TEST: the noninferiority test flips at the interval ends."""
        alpha = 0.025
        for t in [(10, 40, 5, 40), (12, 30, 12, 30), (3, 15, 7, 25), (45, 100, 30, 80)]:
            iv = ratio_score_interval(*t)
            self.assertLessEqual(iv.lower, 1.0)
            at = ratio_noninferiority_test(*t, iv.lower, alpha=alpha)
            self.assertAlmostEqual(at.p_value, alpha, delta=1e-9)
            below = ratio_noninferiority_test(*t, iv.lower * (1 - 1e-6), alpha=alpha)
            above = ratio_noninferiority_test(*t, iv.lower * (1 + 1e-6), alpha=alpha)
            self.assertTrue(below.noninferior)
            self.assertFalse(above.noninferior)
        for t in [(10, 40, 5, 40), (10, 10, 1, 10), (12, 30, 12, 30)]:
            iv = ratio_score_interval(*t)
            self.assertGreaterEqual(iv.upper, 1.0)
            args = {"higher_is_better": False, "alpha": alpha}
            at = ratio_noninferiority_test(*t, iv.upper, **args)
            self.assertAlmostEqual(at.p_value, alpha, delta=1e-9)
            self.assertTrue(
                ratio_noninferiority_test(*t, iv.upper * (1 + 1e-6), **args).noninferior
            )
            self.assertFalse(
                ratio_noninferiority_test(*t, iv.upper * (1 - 1e-6), **args).noninferior
            )

    def test_rint_swap_gives_the_reciprocal_interval(self) -> None:
        """RINT-SWAP: interval(swap) = [1 / U, 1 / L], zero counts included."""
        rng = random.Random(11)
        cases = list(TABLES) + [(0, 8, 5, 9), (4, 9, 0, 12), (0, 5, 0, 7)]
        for _ in range(25):
            n1, n2 = rng.randint(1, 40), rng.randint(1, 40)
            cases.append((rng.randint(0, n1), n1, rng.randint(0, n2), n2))
        for x1, n1, x2, n2 in cases:
            a = ratio_score_interval(x1, n1, x2, n2)
            b = ratio_score_interval(x2, n2, x1, n1)
            inv_u = 0.0 if math.isinf(a.upper) else 1.0 / a.upper
            inv_l = math.inf if a.lower == 0.0 else 1.0 / a.lower
            self.assertAlmostEqual(b.lower, inv_u, delta=1e-12 * max(1.0, inv_u))
            if math.isinf(inv_l):
                self.assertTrue(math.isinf(b.upper))
            else:
                self.assertAlmostEqual(b.upper, inv_l, delta=1e-12 * inv_l)

    def test_rint_hand_one_by_one(self) -> None:
        """RINT-HAND: for (1, 1; 0, 1) the lower end is 2 / z_crit^2."""
        # l(p) = log(theta p) + log(1 - p), maximum at p = 1/2 for theta <= 2,
        # so p1 = theta / 2, v0 = theta / 2 and z = sqrt(2 / theta).
        iv = ratio_score_interval(1, 1, 0, 1)
        self.assertAlmostEqual(iv.lower, 2.0 / Z975**2, delta=1e-12)
        self.assertTrue(math.isinf(iv.upper))
        self.assertAlmostEqual(
            ratio_score_statistic(1, 1, 0, 1, 1.0), math.sqrt(2.0), delta=1e-12
        )

    def test_rint_zero_counts(self) -> None:
        """RINT-ZERO: zero counts give the stated ends and notes."""
        a = ratio_score_interval(0, 20, 5, 20)
        self.assertEqual(a.lower, 0.0)
        self.assertTrue(0.0 < a.upper < 1.0)
        self.assertEqual(a.estimate, 0.0)
        self.assertTrue(any("lower end is 0" in s for s in a.notes))
        b = ratio_score_interval(3, 20, 0, 20)
        self.assertTrue(math.isinf(b.upper) and math.isinf(b.estimate))
        self.assertTrue(0.0 < b.lower < 1.0)
        self.assertTrue(any("upper end is infinite" in s for s in b.notes))
        c = ratio_score_interval(0, 10, 0, 10)
        self.assertEqual((c.lower, c.upper), (0.0, math.inf))
        self.assertTrue(math.isnan(c.estimate))
        self.assertEqual(len(c.notes), 3)
        self.assertEqual(ratio_score_statistic(0, 10, 0, 10, 0.7), 0.0)
        # x1 = n1 and x2 = n2: no special case, the end is a root.
        d = ratio_score_interval(10, 10, 10, 10)
        self.assertAlmostEqual(d.statistic_lower, Z975, delta=1e-9)
        self.assertAlmostEqual(d.statistic_upper, -Z975, delta=1e-9)
        self.assertEqual(d.notes, ())

    def test_rint_exact_coverage_enumeration(self) -> None:
        """RINT-EXACT: the coverage equals a second enumeration."""
        n1, n2 = 9, 11
        g1 = [0.1, 0.3, 0.5, 0.8]
        g2 = [0.2, 0.4, 0.7, 0.9]
        res = ratio_interval_coverage(n1, n2, g1, g2, level=0.9)
        self.assertEqual(res.points, 16)
        ivs = {
            (a, b): ratio_score_interval(a, n1, b, n2, level=0.9)
            for a in range(n1 + 1)
            for b in range(n2 + 1)
        }
        want = []
        for p1 in g1:
            for p2 in g2:
                tot = 0.0
                mass = 0.0
                for (a, b), iv in ivs.items():
                    w = (
                        math.comb(n1, a)
                        * p1**a
                        * (1 - p1) ** (n1 - a)
                        * math.comb(n2, b)
                        * p2**b
                        * (1 - p2) ** (n2 - b)
                    )
                    mass += w
                    if iv.lower <= p1 / p2 <= iv.upper:
                        tot += w
                self.assertAlmostEqual(mass, 1.0, delta=1e-12)
                want.append(tot)
        for got, exp in zip(res.coverage, want, strict=True):
            self.assertAlmostEqual(got, exp, delta=1e-12)
        self.assertAlmostEqual(res.minimum, min(want), delta=1e-12)
        self.assertAlmostEqual(res.mean, sum(want) / len(want), delta=1e-12)
        k = want.index(min(want))
        self.assertEqual(res.argmin, (g1[k // 4], g2[k % 4]))

    def test_rint_exact_coverage_tiny_table(self) -> None:
        """RINT-EXACT: a 1 x 1 table at p = (1/2, 1/2) by hand."""
        res = ratio_interval_coverage(1, 1, [0.5], [0.5])
        l10 = ratio_score_interval(1, 1, 0, 1).lower
        u01 = ratio_score_interval(0, 1, 1, 1).upper
        self.assertAlmostEqual(l10, 2.0 / Z975**2, delta=1e-12)
        self.assertAlmostEqual(u01, 1.0 / l10, delta=1e-12)
        # theta = 1 lies in every interval ([0, inf), [l10, inf), [0, u01],
        # [l11, u11] with l11 < 1 < u11), so the coverage is 1.
        iv11 = ratio_score_interval(1, 1, 1, 1)
        self.assertLess(iv11.lower, 1.0)
        self.assertGreater(iv11.upper, 1.0)
        self.assertLess(l10, 1.0)
        self.assertGreater(u01, 1.0)
        self.assertAlmostEqual(res.coverage[0], 1.0, delta=1e-12)

    def test_rint_exact_coverage_report(self) -> None:
        """RINT-EXACT: minimum and mean coverage for small samples."""
        grid = [i / 20.0 for i in range(1, 20)]
        for n in (12, 25):
            res = ratio_interval_coverage(n, n, grid, grid)
            self.assertEqual(res.points, 361)
            self.assertGreater(res.minimum, 0.90)
            self.assertLessEqual(res.minimum, res.mean)
            self.assertGreater(res.mean, 0.94)
            self.assertLess(res.mean, 0.965)

    def test_rint_sim_matches_exact_coverage(self) -> None:
        """RINT-SIM: seeded simulation against the exact coverage."""
        n1, n2 = 40, 40
        rng = random.Random(20261203)
        reps = 1200
        for p1, p2 in [(0.3, 0.4), (0.15, 0.1)]:
            exact = ratio_interval_coverage(n1, n2, [p1], [p2]).coverage[0]
            hit = 0
            for _ in range(reps):
                # Bernoulli sums: ``random.binomialvariate`` needs Python 3.12.
                x1 = sum(rng.random() < p1 for _ in range(n1))
                x2 = sum(rng.random() < p2 for _ in range(n2))
                iv = ratio_score_interval(x1, n1, x2, n2)
                hit += iv.lower <= p1 / p2 <= iv.upper
            mcse = math.sqrt(exact * (1 - exact) / reps)
            self.assertLess(abs(hit / reps - exact), 4 * mcse)
            self.assertLess(abs(exact - 0.95), 0.03)

    def test_rint_validation(self) -> None:
        """Invalid counts, levels and grids are refused."""
        with self.assertRaises(ValueError):
            ratio_score_interval(3, 2, 1, 5)
        with self.assertRaises(ValueError):
            ratio_score_interval(1, 5, 1, 5, level=1.0)
        with self.assertRaises(ValueError):
            ratio_score_statistic(1, 5, 1, 5, 0.0)
        with self.assertRaises(ValueError):
            ratio_interval_coverage(5, 5, [0.2], [0.0])
        with self.assertRaises(ValueError):
            ratio_interval_coverage(5, 5, [], [0.5])


def _curves(rng: random.Random, n: int, m: int) -> list[list[float]]:
    """Return ``n`` smooth random curves around ``sin(2 pi t)`` plus noise."""
    rows = []
    for _ in range(n):
        a = [rng.gauss(0.0, 1.0) for _ in range(3)]
        row = []
        for j in range(m):
            t = (j + 0.5) / m
            row.append(
                math.sin(2 * math.pi * t)
                + 0.6 * a[0] * math.sin(math.pi * t)
                + 0.4 * a[1] * math.cos(2 * math.pi * t)
                + 0.3 * a[2] * math.sin(3 * math.pi * t)
                + 0.3 * rng.gauss(0.0, 1.0)
            )
        rows.append(row)
    return rows


class MeanBandTest(unittest.TestCase):
    """Checks of the simultaneous band for the mean curve."""

    def test_band_se_mean_and_standard_error(self) -> None:
        """BAND-SE: mean, standard error and band equal direct formulas."""
        data = _curves(random.Random(3), 20, 6)
        grid = [0.1 * j for j in range(6)]
        b = simultaneous_mean_band(data, grid=grid, draws=300, seed=4)
        self.assertEqual(b.grid, tuple(grid))
        for j in range(6):
            col = [r[j] for r in data]
            mu = sum(col) / 20
            s = math.sqrt(sum((v - mu) ** 2 for v in col) / 19)
            self.assertAlmostEqual(b.mean[j], mu, delta=1e-13)
            self.assertAlmostEqual(b.standard_error[j], s / math.sqrt(20), delta=1e-13)
            half = b.critical_value * s / math.sqrt(20)
            self.assertAlmostEqual(b.upper[j], mu + half, delta=1e-12)
            self.assertAlmostEqual(b.lower[j], mu - half, delta=1e-12)
        self.assertEqual((b.n_curves, b.varying_points, b.notes), (20, 6, ()))

    def test_band_order_pointwise_below_bonferroni(self) -> None:
        """BAND-ORDER: pointwise < simultaneous < Bonferroni, both methods."""
        data = _curves(random.Random(8), 30, 8)
        for method in ("wild", "gaussian_max"):
            b = simultaneous_mean_band(data, method=method, draws=600, seed=1)
            self.assertLess(b.pointwise_value, b.critical_value)
            self.assertLess(b.critical_value, b.bonferroni_value)
        z = float(NORMAL.quantile(0.975))
        g = simultaneous_mean_band(data, method="gaussian_max", draws=600)
        self.assertAlmostEqual(g.pointwise_value, z, delta=1e-12)
        self.assertAlmostEqual(
            g.bonferroni_value, float(NORMAL.quantile(1 - 0.025 / 8)), delta=1e-12
        )

    def test_band_one_point_is_the_normal_quantile(self) -> None:
        """BAND-ONE: one grid point gives z_(0.975) within 4 quantile SE."""
        rng = random.Random(6)
        data = [[rng.gauss(0.0, 1.0)] for _ in range(12)]
        b = simultaneous_mean_band(data, method="gaussian_max", draws=40000, seed=2)
        draws = 40000
        dens = 2.0 * float(NORMAL.pdf(Z975))
        se = math.sqrt(0.95 * 0.05 / draws) / dens
        self.assertLess(abs(b.critical_value - Z975), 4 * se)

    def test_band_indep_two_orthogonal_points(self) -> None:
        """BAND-INDEP: orthogonal columns give Phi^-1((1 + sqrt(level)) / 2)."""
        # columns (1, 1, -1, -1) and (1, -1, 1, -1) scaled: sample correlation 0
        data = [
            [5.0 + a, 3.0 + 2.0 * b] for a, b in [(1, 1), (1, -1), (-1, 1), (-1, -1)]
        ]
        draws = 40000
        b = simultaneous_mean_band(data, method="gaussian_max", draws=draws, seed=9)
        want = float(NORMAL.quantile(0.5 * (1.0 + math.sqrt(0.95))))
        phi = float(NORMAL.cdf(want))
        dens = 4.0 * (2.0 * phi - 1.0) * float(NORMAL.pdf(want))
        se = math.sqrt(0.95 * 0.05 / draws) / dens
        self.assertLess(abs(b.critical_value - want), 4 * se)
        self.assertGreater(b.critical_value, Z975)
        self.assertLess(b.critical_value, b.bonferroni_value)

    def test_band_duplicate_columns_and_affine_maps(self) -> None:
        """BAND-DUP and BAND-AFFINE: invariances of the constant."""
        data = _curves(random.Random(12), 15, 1)
        dup = [r + r + r for r in data]
        for method in ("wild", "gaussian_max"):
            one = simultaneous_mean_band(data, method=method, draws=500, seed=5)
            three = simultaneous_mean_band(dup, method=method, draws=500, seed=5)
            self.assertEqual(one.critical_value, three.critical_value)
        wide = _curves(random.Random(13), 15, 5)
        moved = [[3.0 * v - 7.0 for v in r] for r in wide]
        a = simultaneous_mean_band(wide, draws=500, seed=5)
        b = simultaneous_mean_band(moved, draws=500, seed=5)
        self.assertAlmostEqual(a.critical_value, b.critical_value, delta=1e-10)
        for j in range(5):
            self.assertAlmostEqual(b.upper[j], 3.0 * a.upper[j] - 7.0, delta=1e-10)
            self.assertAlmostEqual(b.lower[j], 3.0 * a.lower[j] - 7.0, delta=1e-10)

    def test_band_seed_and_method_determinism(self) -> None:
        """The same seed gives the same band, another seed a different one."""
        data = _curves(random.Random(14), 20, 4)
        a = simultaneous_mean_band(data, draws=300, seed=1)
        b = simultaneous_mean_band(data, draws=300, seed=1)
        c = simultaneous_mean_band(data, draws=300, seed=2)
        d = simultaneous_mean_band(data, draws=300, seed=1, multiplier="gaussian")
        self.assertEqual(a, b)
        self.assertNotEqual(a.critical_value, c.critical_value)
        self.assertNotEqual(a.critical_value, d.critical_value)

    def test_band_cover_whole_curve(self) -> None:
        """BAND-COVER: seeded coverage of the whole mean curve within MCSE."""
        m, n, reps = 8, 30, 160
        mu = [math.sin(2 * math.pi * (j + 0.5) / m) for j in range(m)]
        rng = random.Random(2024)
        counts = {"wild": [0, 0, 0], "gaussian_max": [0, 0, 0]}
        for r in range(reps):
            data = _curves(rng, n, m)
            for method, hit in counts.items():
                b = simultaneous_mean_band(data, method=method, draws=300, seed=r)
                flags = []
                for c in (b.pointwise_value, b.critical_value, b.bonferroni_value):
                    flags.append(
                        all(
                            abs(b.mean[j] - mu[j]) <= c * b.standard_error[j]
                            for j in range(m)
                        )
                    )
                # monotone in the constant, so per data set: point <= band <= Bonf
                self.assertLessEqual(flags[0], flags[1])
                self.assertLessEqual(flags[1], flags[2])
                for k in range(3):
                    hit[k] += flags[k]
        mcse = math.sqrt(0.95 * 0.05 / reps)
        wild = [h / reps for h in counts["wild"]]
        gmax = [h / reps for h in counts["gaussian_max"]]
        self.assertLess(abs(wild[1] - 0.95), 3 * mcse)
        self.assertGreater(wild[2], wild[1] - 1e-12)
        self.assertLess(wild[0], 0.85)
        self.assertGreater(gmax[1], 0.88)
        self.assertLess(gmax[1], 0.97)
        self.assertLess(gmax[0], 0.85)

    def test_band_constant_points_and_validation(self) -> None:
        """Constant grid points have zero width; invalid input is refused."""
        data = [[1.0, v, 2.0] for v in (0.0, 1.0, 3.0, 2.0)]
        b = simultaneous_mean_band(data, draws=200)
        self.assertEqual(b.varying_points, 1)
        self.assertEqual(b.upper[0], b.lower[0])
        self.assertEqual(b.upper[2], b.lower[2])
        self.assertGreater(b.upper[1], b.lower[1])
        self.assertTrue(any("2 constant" in s for s in b.notes))
        with self.assertRaises(ValueError):
            simultaneous_mean_band([[1.0, 1.0]] * 4)
        with self.assertRaises(ValueError):
            simultaneous_mean_band([[1.0], [2.0]])
        with self.assertRaises(ValueError):
            simultaneous_mean_band([[1.0, 2.0], [1.0], [3.0, 4.0]])
        with self.assertRaises(ValueError):
            simultaneous_mean_band([[1.0], [2.0], [math.nan]])
        with self.assertRaises(ValueError):
            simultaneous_mean_band(data, level=1.0)
        with self.assertRaises(ValueError):
            simultaneous_mean_band(data, draws=10)
        with self.assertRaises(ValueError):
            simultaneous_mean_band(data, grid=[0.0, 1.0])
        with self.assertRaises(ValueError):
            simultaneous_mean_band(data, method="other")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            simultaneous_mean_band(data, multiplier="other")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
