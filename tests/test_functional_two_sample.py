"""Two-sample simultaneous band and global permutation tests for curves.

No roadmap fixture covers this package and no source read prints either
procedure, so the oracles are independent routes written in this file, named
without the ``FX-`` prefix:

- DIFF-DIRECT: the difference, the Welch standard error and degrees of
  freedom and the band limits against direct formulas;
- DIFF-ONE: for a known constant second curve the band equals the one-sample
  band of ``measurement.functional_band`` shifted by that curve, with the
  same constant for the same seed;
- DIFF-REPLAY: the constant from the seeded draws recomputed with dense loops;
- DIFF-ONEPOINT and DIFF-ORTHO: the Gaussian maximum against the normal
  quantile for one grid point and against ``Phi^-1((1 + sqrt(level)) / 2)``
  for two grid points with exactly zero correlation;
- DIFF-DUP and DIFF-AFFINE: invariances of the constant and of the band;
- DIFF-COVER: seeded coverage of the whole difference curve within MCSE for
  unequal sizes and covariances, with the pointwise band narrower and its
  whole-curve coverage lower;
- PERM-EXACT: the exact permutation distribution of a small case by a second
  enumeration, and of an integer case by rational arithmetic with exact ties;
- PERM-SWAP: swapping the groups keeps the statistics and p-values;
- PERM-MC: the sampled p-value against the exact one within MCSE;
- PERM-SIZE and PERM-POWER: the size within MCSE under the null and the
  power against a local shift.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import (
    functional_permutation_test,
    mean_difference_band,
    simultaneous_mean_band,
)
from uncertis.stats.distributions import Normal, StudentT

NORMAL = Normal(0.0, 1.0)


def curves(
    rng: random.Random,
    n: int,
    m: int,
    sd: float,
    shift: list[float] | None = None,
    rho: float = 0.6,
) -> list[list[float]]:
    """Return ``n`` smooth correlated curves on ``m`` grid points.

    Args:
        rng: Random generator.
        n: Number of curves.
        m: Number of grid points.
        sd: Scale of the noise.
        shift: Mean curve added to every curve.
        rho: Weight of the common (smooth) part of the noise.

    Returns:
        ``n`` lists of ``m`` values.

    """
    base = shift if shift is not None else [0.0] * m
    out = []
    for _ in range(n):
        a, b = rng.gauss(0.0, 1.0), rng.gauss(0.0, 1.0)
        out.append(
            [
                base[j]
                + sd
                * (
                    rho * (a * math.cos(0.7 * j) + b * math.sin(0.4 * j))
                    + (1.0 - rho) * rng.gauss(0.0, 1.0)
                )
                for j in range(m)
            ]
        )
    return out


def welch_direct(
    g1: list[list[float]], g2: list[list[float]], j: int
) -> tuple[float, float, float]:
    """Return the mean difference, standard error and degrees of freedom."""
    x = [r[j] for r in g1]
    y = [r[j] for r in g2]
    n1, n2 = len(x), len(y)
    mx, my = sum(x) / n1, sum(y) / n2
    v1 = sum((v - mx) ** 2 for v in x) / (n1 - 1) / n1
    v2 = sum((v - my) ** 2 for v in y) / (n2 - 1) / n2
    dof = (v1 + v2) ** 2 / (v1 * v1 / (n1 - 1) + v2 * v2 / (n2 - 1))
    return mx - my, math.sqrt(v1 + v2), dof


class DifferenceBandTest(unittest.TestCase):
    """Checks of the simultaneous band for the difference of two groups."""

    def setUp(self) -> None:
        """Draw two groups of unequal size and spread."""
        rng = random.Random(11)
        self.g1 = curves(rng, 14, 6, 1.0)
        self.g2 = curves(rng, 23, 6, 2.2, shift=[0.3 * j for j in range(6)])

    def test_diff_direct_formulas(self) -> None:
        """DIFF-DIRECT: difference, Welch error, df and limits."""
        band = mean_difference_band(self.g1, self.g2, draws=300, seed=5)
        alpha = 0.05
        for j in range(6):
            d, se, dof = welch_direct(self.g1, self.g2, j)
            self.assertAlmostEqual(band.difference[j], d, delta=1e-12 * (1 + abs(d)))
            self.assertAlmostEqual(band.standard_error[j], se, delta=1e-12 * se)
            self.assertAlmostEqual(band.degrees_of_freedom[j], dof, delta=1e-10 * dof)
            c = band.critical_value
            self.assertAlmostEqual(band.upper[j], d + c * se, delta=1e-12 * (1 + c))
            self.assertAlmostEqual(band.lower[j], d - c * se, delta=1e-12 * (1 + c))
            t = float(StudentT(dof).quantile(1 - alpha / 2))
            self.assertAlmostEqual(band.pointwise_values[j], t, delta=1e-9)
        self.assertEqual((band.n_first, band.n_second), (14, 23))
        self.assertEqual(band.varying_points, 6)

    def test_diff_wider_than_pointwise(self) -> None:
        """The simultaneous constant exceeds every pointwise constant."""
        for method in ("wild", "gaussian_max"):
            band = mean_difference_band(
                self.g1, self.g2, method=method, draws=1000, seed=2
            )
            self.assertGreater(band.critical_value, max(band.pointwise_values))
            self.assertGreater(band.bonferroni_value, max(band.pointwise_values))
            for j in range(6):
                self.assertGreater(band.upper[j], band.pointwise_upper[j])
                self.assertLess(band.lower[j], band.pointwise_lower[j])

    def test_diff_one_sample_equivalence(self) -> None:
        """DIFF-ONE: a known constant second curve gives the one-sample band."""
        ref = [0.5, -1.0, 2.0, 0.0, 3.0, -0.25]
        for method in ("wild", "gaussian_max"):
            for mult in ("rademacher", "gaussian"):
                one = simultaneous_mean_band(
                    self.g1, method=method, multiplier=mult, draws=400, seed=9
                )
                two = mean_difference_band(
                    self.g1,
                    reference=ref,
                    method=method,
                    multiplier=mult,
                    draws=400,
                    seed=9,
                )
                self.assertAlmostEqual(
                    two.critical_value, one.critical_value, delta=1e-12
                )
                self.assertEqual(two.n_second, 0)
                for j in range(6):
                    self.assertAlmostEqual(
                        two.difference[j], one.mean[j] - ref[j], delta=1e-12
                    )
                    self.assertAlmostEqual(
                        two.standard_error[j], one.standard_error[j], delta=1e-12
                    )
                    self.assertAlmostEqual(
                        two.lower[j], one.lower[j] - ref[j], delta=1e-11
                    )
                    self.assertAlmostEqual(
                        two.upper[j], one.upper[j] - ref[j], delta=1e-11
                    )
                    self.assertAlmostEqual(two.degrees_of_freedom[j], 13.0, delta=1e-10)
                self.assertAlmostEqual(
                    two.pointwise_values[0], one.pointwise_value, delta=1e-9
                )
                self.assertAlmostEqual(
                    two.bonferroni_value, one.bonferroni_value, delta=1e-9
                )

    def test_diff_one_sample_constant_columns(self) -> None:
        """Constant grid points are handled like the one-sample band."""
        g = [[row[0], 1.5, row[2]] for row in self.g1]
        one = simultaneous_mean_band(g, draws=300, seed=4)
        two = mean_difference_band(g, reference=[0.0, 1.5, 0.0], draws=300, seed=4)
        self.assertEqual(two.varying_points, 2)
        self.assertEqual(two.standard_error[1], 0.0)
        self.assertAlmostEqual(two.critical_value, one.critical_value, delta=1e-12)
        self.assertEqual(len(two.notes), 1)

    def test_diff_replay_with_dense_loops(self) -> None:
        """DIFF-REPLAY: the constant from the same draws by dense loops."""
        n1, n2, m = len(self.g1), len(self.g2), 6
        mean1 = [sum(r[j] for r in self.g1) / n1 for j in range(m)]
        mean2 = [sum(r[j] for r in self.g2) / n2 for j in range(m)]
        e1 = [[r[j] - mean1[j] for j in range(m)] for r in self.g1]
        e2 = [[r[j] - mean2[j] for j in range(m)] for r in self.g2]
        for method, mult in (("wild", "rademacher"), ("gaussian_max", "gaussian")):
            draws, seed = 250, 21
            rng = random.Random(seed)
            maxima = []
            for _ in range(draws):
                if method == "wild" and mult == "rademacher":
                    x1 = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n1)]
                    x2 = [1.0 if rng.random() < 0.5 else -1.0 for _ in range(n2)]
                else:
                    x1 = [rng.gauss(0.0, 1.0) for _ in range(n1)]
                    x2 = [rng.gauss(0.0, 1.0) for _ in range(n2)]
                top = 0.0
                for j in range(m):
                    u = [x1[i] * e1[i][j] for i in range(n1)]
                    w = [x2[i] * e2[i][j] for i in range(n2)]
                    num = sum(u) / n1 - sum(w) / n2
                    if method == "wild":
                        mu, mw = sum(u) / n1, sum(w) / n2
                        v = sum((a - mu) ** 2 for a in u) / (n1 * (n1 - 1))
                        v += sum((a - mw) ** 2 for a in w) / (n2 * (n2 - 1))
                    else:
                        v = sum(e1[i][j] ** 2 for i in range(n1)) / n1**2
                        v += sum(e2[i][j] ** 2 for i in range(n2)) / n2**2
                    top = max(top, abs(num) / math.sqrt(v))
                maxima.append(top)
            maxima.sort()
            expected = maxima[math.ceil(0.95 * (draws + 1)) - 1]
            band = mean_difference_band(
                self.g1,
                self.g2,
                method=method,
                multiplier=mult,
                draws=draws,
                seed=seed,
            )
            self.assertAlmostEqual(band.critical_value, expected, delta=1e-9)

    def test_diff_one_grid_point_gaussian_maximum(self) -> None:
        """DIFF-ONEPOINT: one grid point gives the normal quantile."""
        rng = random.Random(3)
        g1 = [[rng.gauss(0, 1)] for _ in range(9)]
        g2 = [[rng.gauss(1, 3)] for _ in range(15)]
        draws = 40000
        band = mean_difference_band(
            g1, g2, method="gaussian_max", draws=draws, seed=1, level=0.95
        )
        z = float(NORMAL.quantile(0.975))
        p = 0.95
        dens = 2.0 * float(NORMAL.pdf(z))
        mcse = math.sqrt(p * (1 - p) / draws) / dens
        self.assertLess(abs(band.critical_value - z), 4 * mcse)

    def test_diff_orthogonal_points(self) -> None:
        """DIFF-ORTHO: zero correlation gives Phi^-1((1 + sqrt(level)) / 2)."""
        w8 = [
            [1, 1, 1, 1, -1, -1, -1, -1],
            [1, 1, -1, -1, 1, 1, -1, -1],
        ]
        w4 = [[1, 1, -1, -1], [1, -1, 1, -1]]
        g1 = [[2.0 * w8[0][i] + 5.0, 0.7 * w8[1][i] - 1.0] for i in range(8)]
        g2 = [[1.3 * w4[0][i] + 2.0, 3.1 * w4[1][i]] for i in range(4)]
        draws = 40000
        level = 0.9
        band = mean_difference_band(
            g1, g2, method="gaussian_max", draws=draws, seed=7, level=level
        )
        c0 = float(NORMAL.quantile((1 + math.sqrt(level)) / 2))
        dens = 2.0 * 2.0 * float(NORMAL.pdf(c0)) * (2 * float(NORMAL.cdf(c0)) - 1)
        mcse = math.sqrt(level * (1 - level) / draws) / dens
        self.assertLess(abs(band.critical_value - c0), 4 * mcse)

    def test_diff_duplicate_column_and_affine_invariance(self) -> None:
        """DIFF-DUP and DIFF-AFFINE: invariances of the constant."""
        a = mean_difference_band(self.g1, self.g2, draws=300, seed=8)
        dup1 = [r + [r[2], r[2]] for r in self.g1]
        dup2 = [r + [r[2], r[2]] for r in self.g2]
        single = mean_difference_band(
            [[r[2]] for r in self.g1], [[r[2]] for r in self.g2], draws=300, seed=8
        )
        three = mean_difference_band(
            [[r[2], r[2], r[2]] for r in self.g1],
            [[r[2], r[2], r[2]] for r in self.g2],
            draws=300,
            seed=8,
        )
        self.assertAlmostEqual(single.critical_value, three.critical_value, delta=1e-12)
        wide = mean_difference_band(dup1, dup2, draws=300, seed=8)
        self.assertEqual(wide.varying_points, 8)
        scaled = mean_difference_band(
            [[3.0 * v - 7.0 for v in r] for r in self.g1],
            [[3.0 * v - 7.0 for v in r] for r in self.g2],
            draws=300,
            seed=8,
        )
        self.assertAlmostEqual(scaled.critical_value, a.critical_value, delta=1e-9)
        for j in range(6):
            self.assertAlmostEqual(
                scaled.difference[j], 3.0 * a.difference[j], delta=1e-10
            )
            self.assertAlmostEqual(
                scaled.upper[j], 3.0 * a.upper[j], delta=1e-9 * (1 + abs(a.upper[j]))
            )

    def test_diff_whole_curve_coverage(self) -> None:
        """DIFF-COVER: coverage of the difference curve within MCSE."""
        m, reps = 6, 200
        delta = [0.5 * math.sin(0.6 * j) for j in range(m)]
        rng = random.Random(2024)
        cover = pointwise_cover = 0
        wider = 0
        for r in range(reps):
            g1 = curves(rng, 18, m, 1.0, shift=delta)
            g2 = curves(rng, 31, m, 2.4, rho=0.3)
            band = mean_difference_band(g1, g2, draws=400, seed=r)
            cover += all(band.lower[j] <= delta[j] <= band.upper[j] for j in range(m))
            pointwise_cover += all(
                band.pointwise_lower[j] <= delta[j] <= band.pointwise_upper[j]
                for j in range(m)
            )
            wider += band.critical_value > max(band.pointwise_values)
        cov, pcov = cover / reps, pointwise_cover / reps
        mcse = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(cov - 0.95), 4 * mcse)
        self.assertLess(pcov, cov - 0.1)
        self.assertEqual(wider, reps)

    def test_diff_invalid_inputs(self) -> None:
        """Invalid arguments are refused."""
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1)
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1, self.g2, reference=[0.0] * 6)
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1[:2], self.g2)
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1, [r[:5] for r in self.g2])
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1, reference=[0.0] * 5)
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1, self.g2, draws=10)
        with self.assertRaises(ValueError):
            mean_difference_band(self.g1, self.g2, level=1.0)
        with self.assertRaises(ValueError):
            mean_difference_band([[1.0, 2.0]] * 4, [[1.0, 2.0]] * 4)


def direct_p_values(
    g1: list[list[float]], g2: list[list[float]], grid: list[float]
) -> tuple[float, float, float, float]:
    """Exact permutation distribution by a second enumeration."""
    pooled = g1 + g2
    n, n1, m = len(pooled), len(g1), len(g1[0])
    w = [0.0] * m
    for j in range(m - 1):
        h = 0.5 * (grid[j + 1] - grid[j])
        w[j] += h
        w[j + 1] += h

    def stat(idx: tuple[int, ...]) -> tuple[float, float]:
        rest = [i for i in range(n) if i not in idx]
        mx = 0.0
        integ = 0.0
        for j in range(m):
            x = [pooled[i][j] for i in idx]
            y = [pooled[i][j] for i in rest]
            if max(pooled[i][j] for i in range(n)) == min(
                pooled[i][j] for i in range(n)
            ):
                continue
            mx_, my_ = sum(x) / len(x), sum(y) / len(y)
            v = sum((a - mx_) ** 2 for a in x) / (len(x) - 1) / len(x)
            v += sum((a - my_) ** 2 for a in y) / (len(y) - 1) / len(y)
            t = (mx_ - my_) / math.sqrt(v)
            mx = max(mx, abs(t))
            integ += w[j] * t * t
        return mx, integ

    obs = stat(tuple(range(n1)))
    cm = ci = total = 0
    for idx in itertools.combinations(range(n), n1):
        s = stat(idx)
        cm += s[0] >= obs[0] * (1 - 1e-9)
        ci += s[1] >= obs[1] * (1 - 1e-9)
        total += 1
    return cm / total, ci / total, obs[0], obs[1]


class PermutationTestTest(unittest.TestCase):
    """Checks of the global permutation test."""

    def test_perm_exact_small_case(self) -> None:
        """PERM-EXACT: the exact p-values against a second enumeration."""
        rng = random.Random(31)
        g1 = curves(rng, 4, 4, 1.0, shift=[0.9, 1.2, 0.8, 0.1])
        g2 = curves(rng, 5, 4, 1.0)
        grid = [0.0, 0.5, 1.5, 2.0]
        res = functional_permutation_test(g1, g2, grid=grid)
        pm, pi, smax, sint = direct_p_values(g1, g2, grid)
        self.assertTrue(res.exact)
        self.assertEqual(res.n_permutations, math.comb(9, 4))
        self.assertEqual(res.p_max, pm)
        self.assertEqual(res.p_integrated, pi)
        self.assertAlmostEqual(res.max_statistic, smax, delta=1e-12 * smax)
        self.assertAlmostEqual(res.integrated_statistic, sint, delta=1e-12 * sint)
        self.assertGreaterEqual(res.p_max, 1 / 126)
        for j in range(4):
            d, se, _ = welch_direct(g1, g2, j)
            self.assertAlmostEqual(res.t_values[j], d / se, delta=1e-12)

    def test_perm_integer_ties_by_rational_arithmetic(self) -> None:
        """PERM-EXACT: tied statistics counted exactly with fractions."""
        g1 = [[1, 4], [2, 4], [3, 6]]
        g2 = [[2, 5], [3, 5], [4, 7]]
        pooled = g1 + g2
        n1 = 3

        def t2(idx: tuple[int, ...], j: int) -> Fraction | float:
            rest = [i for i in range(6) if i not in idx]
            x = [Fraction(pooled[i][j]) for i in idx]
            y = [Fraction(pooled[i][j]) for i in rest]
            mx, my = sum(x) / 3, sum(y) / 3
            v = sum((a - mx) ** 2 for a in x) / 2 / 3
            v += sum((a - my) ** 2 for a in y) / 2 / 3
            d = mx - my
            if v == 0:
                return math.inf if d != 0 else Fraction(0)
            return d * d / v

        def stats(idx: tuple[int, ...]) -> tuple[Fraction | float, Fraction | float]:
            a, b = t2(idx, 0), t2(idx, 1)
            return max(a, b), a + b

        obs = stats(tuple(range(n1)))
        cm = ci = 0
        for idx in itertools.combinations(range(6), n1):
            s = stats(idx)
            cm += s[0] >= obs[0]
            ci += s[1] >= obs[1]
        res = functional_permutation_test(g1, g2, grid=[0.0, 1.0])
        self.assertEqual(res.p_max, cm / 20)
        self.assertEqual(res.p_integrated, ci / 20)

    def test_perm_swap_groups(self) -> None:
        """PERM-SWAP: swapping the groups keeps statistics and p-values."""
        rng = random.Random(5)
        g1 = curves(rng, 5, 3, 1.0, shift=[0.5, 0.5, 0.5])
        g2 = curves(rng, 6, 3, 1.5)
        a = functional_permutation_test(g1, g2)
        b = functional_permutation_test(g2, g1)
        self.assertEqual(a.p_max, b.p_max)
        self.assertEqual(a.p_integrated, b.p_integrated)
        self.assertAlmostEqual(a.max_statistic, b.max_statistic, delta=1e-12)
        self.assertAlmostEqual(
            a.integrated_statistic, b.integrated_statistic, delta=1e-11
        )

    def test_perm_sampled_against_exact(self) -> None:
        """PERM-MC: the sampled p-value against the exact one within MCSE."""
        rng = random.Random(77)
        g1 = curves(rng, 6, 4, 1.0, shift=[0.8, 0.9, 0.6, 0.7])
        g2 = curves(rng, 6, 4, 1.0)
        exact = functional_permutation_test(g1, g2)
        self.assertTrue(exact.exact)
        b = 20000
        mc = functional_permutation_test(g1, g2, max_exact=1, permutations=b, seed=3)
        self.assertFalse(mc.exact)
        self.assertEqual(mc.n_permutations, b)
        for pe, pm in ((exact.p_max, mc.p_max), (exact.p_integrated, mc.p_integrated)):
            self.assertLess(abs(pm - pe), 4 * math.sqrt(pe * (1 - pe) / b) + 1.0 / b)

    def test_perm_size_under_the_null(self) -> None:
        """PERM-SIZE: the rejection rate at 0.05 within MCSE under the null."""
        reps, b, m = 400, 199, 5
        rng = random.Random(404)
        rej_max = rej_int = 0
        for r in range(reps):
            g1 = curves(rng, 10, m, 1.0)
            g2 = curves(rng, 10, m, 1.0)
            res = functional_permutation_test(
                g1, g2, max_exact=1, permutations=b, seed=r
            )
            rej_max += res.p_max <= 0.05
            rej_int += res.p_integrated <= 0.05
        mcse = math.sqrt(0.05 * 0.95 / reps)
        self.assertLess(abs(rej_max / reps - 0.05), 4 * mcse)
        self.assertLess(abs(rej_int / reps - 0.05), 4 * mcse)

    def test_perm_power_against_local_shift(self) -> None:
        """PERM-POWER: power rises with a local shift and exceeds the size."""
        reps, b, m = 150, 199, 5
        bump = [0.0, 0.5, 1.0, 0.5, 0.0]
        power: dict[float, list[int]] = {}
        for scale in (0.0, 0.5, 1.2):
            rng = random.Random(909)
            rm = ri = 0
            for r in range(reps):
                g1 = curves(rng, 10, m, 1.0, shift=[scale * v for v in bump])
                g2 = curves(rng, 10, m, 1.0)
                res = functional_permutation_test(
                    g1, g2, max_exact=1, permutations=b, seed=r
                )
                rm += res.p_max <= 0.05
                ri += res.p_integrated <= 0.05
            power[scale] = [rm, ri]
        for k in (0, 1):
            self.assertLess(power[0.0][k] / reps, 0.15)
            self.assertGreater(power[0.5][k], power[0.0][k])
            self.assertGreater(power[1.2][k], power[0.5][k])
            self.assertGreater(power[1.2][k] / reps, 0.5)

    def test_perm_invalid_inputs(self) -> None:
        """Invalid arguments are refused."""
        g = [[1.0, 2.0], [2.0, 1.0], [0.5, 0.2], [3.0, 1.0]]
        with self.assertRaises(ValueError):
            functional_permutation_test(g[:2], g)
        with self.assertRaises(ValueError):
            functional_permutation_test(g, [r[:1] for r in g])
        with self.assertRaises(ValueError):
            functional_permutation_test(g, g, grid=[1.0, 1.0])
        with self.assertRaises(ValueError):
            functional_permutation_test(g, g, permutations=10)
        with self.assertRaises(ValueError):
            functional_permutation_test(g, g, max_exact=0)

    def test_perm_constant_column_and_infinite_statistic(self) -> None:
        """A pooled-constant point has t = 0 and separated constants give inf."""
        g1 = [[1.0, 5.0], [1.0, 5.0], [1.0, 5.0]]
        g2 = [[1.0, 9.0], [1.0, 9.0], [1.0, 9.0]]
        res = functional_permutation_test(g1, g2)
        self.assertEqual(res.t_values[0], 0.0)
        self.assertEqual(res.t_values[1], -math.inf)
        self.assertEqual(res.max_statistic, math.inf)
        self.assertAlmostEqual(res.p_max, 2 / 20, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
