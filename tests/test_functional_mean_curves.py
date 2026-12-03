"""Permutation test of two mean curves and weighted functional components.

The permutation test is ``measurement.functional_mean_curves``; the weighted
components are the ``weights`` argument of ``measurement.functional_pca``.

No roadmap fixture covers this package and no source read prints either
procedure, so the oracles are independent routes written in this file, named
without the ``FX-`` prefix:

- PERM-DIRECT: the observed statistics against direct formulas;
- PERM-RATIONAL: the exact p-values against a second enumeration in rational
  arithmetic (integer data with exact ties, and float data converted to exact
  fractions);
- PERM-SWAP, PERM-INVARIANCE: swapping the groups, adding a constant curve
  and rescaling leave the p-values unchanged;
- PERM-EXTREME: completely separated groups give the smallest attainable
  p-value, and a sampled p-value has the form ``k / (B + 1)`` with ``k >= 1``;
- PERM-MC: the sampled p-value against the exact one within four Monte Carlo
  standard errors, and a wrong sampler (labels drawn independently, group
  sizes ignored) rejected by the same band;
- PERM-SIZE and PERM-POWER: the rejection rate at 0.05 under equal laws
  within four standard errors of 0.05 or below, and above 0.05 under a broad
  and a local shift;
- FPCA-DENSE: the weighted eigenproblem against power iteration with
  deflation on the nonsymmetric matrix ``S W`` of an unequal grid, the eigen
  equation, the weighted Gram matrix and the trace;
- FPCA-SCALE: weights multiplied by a constant ``c`` multiply the eigenvalues
  by ``c`` and divide the components by ``sqrt(c)``;
- FPCA-KNOWN: curves built from known orthonormal functions with exactly
  known score variances (Hadamard columns) and no noise;
- FPCA-RECON: the reconstruction from all components returns the data, and
  the truncation error equals the direct weighted error and the discarded
  eigenvalues;
- FPCA-DEFAULT: ``weights=None`` equals explicit trapezoid weights computed in
  this file, so the default behaviour is the trapezoid one;
- FPCA-SIGN, FPCA-TRUNC: the sign convention asserted directly, and
  ``components_for`` refusing a target that truncated components cannot reach;
- PERM-MIN: the smallest p-values of 2 + 2 curves and of a zero statistic.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from probstat.measurement import functional_pca, mean_curve_permutation_test

GRID = [0.0, 0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
BROAD = [1.2] * 8
BUMP = [2.0 * math.exp(-(((t - 0.5) / 0.15) ** 2)) for t in GRID]
MILD = [0.8 * math.exp(-(((t - 0.5) / 0.25) ** 2)) for t in GRID]


def trapezoid(grid: list[float]) -> list[float]:
    """Return trapezoid weights computed from the interval lengths.

    Args:
        grid: Strictly increasing grid.

    Returns:
        The weights, from the sum of half the two neighbouring intervals.

    """
    h = [b - a for a, b in zip(grid, grid[1:], strict=False)]
    w = [0.0] * len(grid)
    for j, step in enumerate(h):
        w[j] += step / 2
        w[j + 1] += step / 2
    return w


def process_curves(
    rng: random.Random, n: int, shift: list[float] | None = None
) -> list[list[float]]:
    """Return ``n`` smooth curves of a seeded Gaussian process on ``GRID``.

    Args:
        rng: Random generator.
        n: Number of curves.
        shift: Optional mean curve added to every curve.

    Returns:
        Curves ``a cos(pi t / 2) + b sin(2 pi t) + 0.2 e`` with ``a`` and
        ``b`` normal of standard deviations 1 and 0.5 and ``e`` standard
        normal at each point.

    """
    out = []
    for _ in range(n):
        a, b = rng.gauss(0, 1), rng.gauss(0, 0.5)
        out.append(
            [
                a * math.cos(math.pi * t / 2)
                + b * math.sin(2 * math.pi * t)
                + 0.2 * rng.gauss(0, 1)
                + (shift[j] if shift else 0.0)
                for j, t in enumerate(GRID)
            ]
        )
    return out


def direct_stats(
    pooled: list[list[float]], idx: list[int], w: list[float]
) -> tuple[float, float]:
    """Return ``max |d|`` and ``sum w d^2`` of one assignment, directly.

    Args:
        pooled: All curves.
        idx: Indices assigned to the first group.
        w: Trapezoid weights.

    Returns:
        The two statistics from the raw group means.

    """
    rest = [i for i in range(len(pooled)) if i not in idx]
    d = [
        sum(pooled[i][j] for i in idx) / len(idx)
        - sum(pooled[i][j] for i in rest) / len(rest)
        for j in range(len(w))
    ]
    return max(abs(x) for x in d), sum(wj * x * x for wj, x in zip(w, d, strict=True))


def exact_p_values(
    g1: list[list[float]], g2: list[list[float]], grid: list[float]
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return observed statistics and p-values by enumeration in fractions.

    Args:
        g1: First group (floats or integers, converted to exact fractions).
        g2: Second group.
        grid: Grid values.

    Returns:
        ``T_sup`` and ``T_L2`` observed, then the exact permutation p-values
        of ``T_sup`` and ``T_L2`` (ties counted as at least as large).

    """
    pooled = [[Fraction(v) for v in r] for r in g1 + g2]
    n1, n = len(g1), len(g1) + len(g2)
    n2 = n - n1
    gf = [Fraction(v) for v in grid]
    m = len(gf)
    w = [Fraction(0)] * m
    for j in range(m - 1):
        w[j] += (gf[j + 1] - gf[j]) / 2
        w[j + 1] += (gf[j + 1] - gf[j]) / 2

    def stat(idx: tuple[int, ...]) -> tuple[Fraction, Fraction]:
        """Return the two statistics of one assignment in exact fractions."""
        rest = [i for i in range(n) if i not in idx]
        d = [
            sum(pooled[i][j] for i in idx) / n1 - sum(pooled[i][j] for i in rest) / n2
            for j in range(m)
        ]
        return max(abs(x) for x in d), sum(w[j] * d[j] * d[j] for j in range(m))

    obs = stat(tuple(range(n1)))
    cs = cl = total = 0
    for idx in itertools.combinations(range(n), n1):
        a, b = stat(idx)
        total += 1
        cs += a >= obs[0]
        cl += b >= obs[1]
    return obs[0], obs[1], Fraction(cs, total), Fraction(cl, total)


class TestPermutationStatistics(unittest.TestCase):
    """Observed statistics and exact p-values against independent routes."""

    def test_perm_direct_statistics(self) -> None:
        """PERM-DIRECT: ``max |d|`` and ``sum w d^2`` from the raw means."""
        rng = random.Random(1)
        g1, g2 = process_curves(rng, 5, BUMP), process_curves(rng, 4)
        r = mean_curve_permutation_test(g1, g2, grid=GRID)
        d = [sum(c[j] for c in g1) / 5 - sum(c[j] for c in g2) / 4 for j in range(8)]
        w = trapezoid(GRID)
        for got, want in zip(r.difference, d, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12 * (1 + abs(want)))
        self.assertAlmostEqual(r.sup_statistic, max(abs(x) for x in d), delta=1e-12)
        want_l2 = sum(wj * x * x for wj, x in zip(w, d, strict=True))
        self.assertAlmostEqual(r.l2_statistic, want_l2, delta=1e-12 * want_l2)
        for got, want in zip(r.weights, w, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        self.assertTrue(r.exact)
        self.assertEqual(r.n_permutations, math.comb(9, 5))

    def test_perm_rational_integer_ties(self) -> None:
        """PERM-RATIONAL: integer curves with exact ties, 3 + 3 curves."""
        g1 = [[1, 0, 2], [0, 3, 3], [3, 3, 1]]
        g2 = [[0, 3, 0], [3, 3, 0], [3, 2, 1]]
        grid = [0.0, 1.0, 3.0]
        ts, tl, ps, pl = exact_p_values(g1, g2, grid)
        r = mean_curve_permutation_test(g1, g2, grid=grid)
        self.assertEqual(r.n_permutations, 20)
        self.assertAlmostEqual(r.sup_statistic, float(ts), delta=1e-14)
        self.assertAlmostEqual(r.l2_statistic, float(tl), delta=1e-13)
        self.assertEqual(round(r.p_sup * 20), ps * 20)
        self.assertEqual(round(r.p_l2 * 20), pl * 20)
        self.assertAlmostEqual(r.p_sup, float(ps), delta=1e-15)
        self.assertAlmostEqual(r.p_l2, float(pl), delta=1e-15)
        # the counts are 6 and 10 of 20, so ties (more than the observed
        # assignment and its complement) are counted
        self.assertEqual((ps * 20, pl * 20), (6, 10))

    def test_perm_rational_float_data(self) -> None:
        """PERM-RATIONAL: float curves, 5 + 4 curves, exact fractions."""
        rng = random.Random(2)
        g1, g2 = process_curves(rng, 5, BUMP), process_curves(rng, 4)
        ts, tl, ps, pl = exact_p_values(g1, g2, GRID)
        r = mean_curve_permutation_test(g1, g2, grid=GRID)
        self.assertEqual(round(r.p_sup * 126), ps * 126)
        self.assertEqual(round(r.p_l2 * 126), pl * 126)
        self.assertAlmostEqual(r.p_sup, float(ps), delta=1e-15)
        self.assertAlmostEqual(r.p_l2, float(pl), delta=1e-15)
        self.assertAlmostEqual(r.sup_statistic, float(ts), delta=1e-12)

    def test_perm_swap_and_invariance(self) -> None:
        """PERM-SWAP, PERM-INVARIANCE: relabelling, shifting and rescaling."""
        rng = random.Random(3)
        g1, g2 = process_curves(rng, 5, BUMP), process_curves(rng, 6)
        base = mean_curve_permutation_test(g1, g2, grid=GRID)
        swap = mean_curve_permutation_test(g2, g1, grid=GRID)
        self.assertAlmostEqual(swap.sup_statistic, base.sup_statistic, delta=1e-13)
        self.assertAlmostEqual(swap.l2_statistic, base.l2_statistic, delta=1e-13)
        self.assertAlmostEqual(swap.p_sup, base.p_sup, delta=1e-15)
        self.assertAlmostEqual(swap.p_l2, base.p_l2, delta=1e-15)
        offset = [0.3 + 0.7 * j for j in range(8)]
        s1 = [[3.0 * v + offset[j] for j, v in enumerate(c)] for c in g1]
        s2 = [[3.0 * v + offset[j] for j, v in enumerate(c)] for c in g2]
        moved = mean_curve_permutation_test(s1, s2, grid=GRID)
        self.assertAlmostEqual(moved.p_sup, base.p_sup, delta=1e-15)
        self.assertAlmostEqual(moved.p_l2, base.p_l2, delta=1e-15)
        self.assertAlmostEqual(
            moved.sup_statistic, 3.0 * base.sup_statistic, delta=1e-12
        )

    def test_perm_extreme_and_sampled_form(self) -> None:
        """PERM-EXTREME: the smallest attainable p and the ``k / (B + 1)`` form."""
        rng = random.Random(4)
        g1, g2 = process_curves(rng, 4), process_curves(rng, 4, [100.0] * 8)
        r = mean_curve_permutation_test(g1, g2, grid=GRID)
        self.assertAlmostEqual(r.p_sup, 2 / 70, delta=1e-15)
        self.assertAlmostEqual(r.p_l2, 2 / 70, delta=1e-15)
        g3, g4 = process_curves(rng, 3), process_curves(rng, 5, [100.0] * 8)
        r = mean_curve_permutation_test(g3, g4, grid=GRID)
        self.assertAlmostEqual(r.p_sup, 1 / 56, delta=1e-15)
        self.assertAlmostEqual(r.p_l2, 1 / 56, delta=1e-15)
        sampled = mean_curve_permutation_test(
            g3, g4, grid=GRID, permutations=199, max_exact=1, seed=9
        )
        self.assertFalse(sampled.exact)
        self.assertEqual(sampled.n_permutations, 199)
        # replay of the sampling rule: the seeded draws counted directly
        pooled = g3 + g4
        w = trapezoid(GRID)
        gen = random.Random(9)
        cs = cl = 0
        for _ in range(199):
            idx = gen.sample(range(8), 3)
            sup, l2 = direct_stats(pooled, idx, w)
            cs += sup >= sampled.sup_statistic * (1 - 1e-9)
            cl += l2 >= sampled.l2_statistic * (1 - 1e-9)
        self.assertAlmostEqual(sampled.p_sup, (1 + cs) / 200, delta=1e-15)
        self.assertAlmostEqual(sampled.p_l2, (1 + cl) / 200, delta=1e-15)
        self.assertGreaterEqual(sampled.p_sup, 1 / 200)

    def test_perm_minimum_groups_and_zero_statistic(self) -> None:
        """PERM-MIN: 2 + 2 curves cannot give a p-value below 1/3.

        Even completely separated groups of 2 + 2 curves give ``2 / 6``
        (the assignment and its complement), and identical group means give
        a zero statistic and ``p = 1``.
        """
        g1 = [[0.0, 0.0], [0.1, 0.2]]
        g2 = [[100.0, 100.0], [100.2, 100.1]]
        r = mean_curve_permutation_test(g1, g2)
        self.assertAlmostEqual(r.p_sup, 1 / 3, delta=1e-15)
        self.assertAlmostEqual(r.p_l2, 1 / 3, delta=1e-15)
        same = mean_curve_permutation_test(
            [[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [1.0, 2.0]]
        )
        self.assertEqual(same.sup_statistic, 0.0)
        self.assertEqual((same.p_sup, same.p_l2), (1.0, 1.0))
        r3 = mean_curve_permutation_test(g1, g2 + [[100.0, 99.0]])
        self.assertAlmostEqual(r3.p_sup, 0.1, delta=1e-15)

    def test_perm_reported_statistic_is_the_counted_one(self) -> None:
        """PERM-DIRECT: the reported statistics reproduce the exact counts."""
        rng = random.Random(14)
        g1, g2 = process_curves(rng, 5, MILD), process_curves(rng, 5)
        r = mean_curve_permutation_test(g1, g2, grid=GRID)
        w = trapezoid(GRID)
        pooled = g1 + g2
        cs = cl = 0
        for idx in itertools.combinations(range(10), 5):
            a, b = direct_stats(pooled, list(idx), w)
            cs += a >= r.sup_statistic * (1 - 1e-9)
            cl += b >= r.l2_statistic * (1 - 1e-9)
        self.assertAlmostEqual(r.p_sup, cs / 252, delta=1e-15)
        self.assertAlmostEqual(r.p_l2, cl / 252, delta=1e-15)

    def test_perm_refusals(self) -> None:
        """PERM-DIRECT: invalid input is refused with a reason."""
        ok = [[0.0, 1.0], [1.0, 2.0], [0.5, 0.2]]
        with self.assertRaisesRegex(ValueError, "at least two"):
            mean_curve_permutation_test(ok[:1], ok)
        with self.assertRaisesRegex(ValueError, "same number"):
            mean_curve_permutation_test(ok, [[0.0], [1.0]])
        with self.assertRaisesRegex(ValueError, "finite"):
            mean_curve_permutation_test(ok, [[0.0, math.nan], [1.0, 2.0]])
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            mean_curve_permutation_test(ok, ok, grid=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "at least 99"):
            mean_curve_permutation_test(ok, ok, permutations=50)


class TestPermutationMonteCarlo(unittest.TestCase):
    """Sampled p-values, size and power with Monte Carlo bands."""

    def test_perm_mc_against_exact_and_wrong_sampler(self) -> None:
        """PERM-MC: 20000 sampled labels within 4 SE of the exact p of 6 + 6.

        The band is four standard errors ``sqrt(p (1 - p) / B)`` of the
        sampled p-value (0.0028 and 0.0033 here). A sampler that draws the
        labels independently with probability 1/2 and ignores the group
        sizes is off by about 0.033 and 0.028, which is 12 and 9 standard
        errors, so the band rejects it. A missing ``+ 1`` in the sampled
        p-value changes it by about 4e-5 and is not detected by this band.
        """
        rng = random.Random(5)
        g1, g2 = process_curves(rng, 6, MILD), process_curves(rng, 6)
        ex = mean_curve_permutation_test(g1, g2, grid=GRID)
        self.assertEqual(ex.n_permutations, 924)
        b = 20000
        mc = mean_curve_permutation_test(
            g1, g2, grid=GRID, permutations=b, max_exact=1, seed=3
        )
        self.assertFalse(mc.exact)
        for e, got in ((ex.p_sup, mc.p_sup), (ex.p_l2, mc.p_l2)):
            se = math.sqrt(e * (1 - e) / b)
            self.assertLess(abs(got - e), 4 * se)
        pooled = g1 + g2
        w = trapezoid(GRID)
        gen = random.Random(1)
        cs = cl = 0
        for _ in range(b):
            while True:
                idx = [i for i in range(12) if gen.random() < 0.5]
                if 2 <= len(idx) <= 10:
                    break
            rest = [i for i in range(12) if i not in idx]
            d = [
                sum(pooled[i][j] for i in idx) / len(idx)
                - sum(pooled[i][j] for i in rest) / len(rest)
                for j in range(8)
            ]
            cs += max(abs(x) for x in d) >= ex.sup_statistic * (1 - 1e-9)
            cl += sum(wj * x * x for wj, x in zip(w, d, strict=True)) >= (
                ex.l2_statistic * (1 - 1e-9)
            )
        for e, got in ((ex.p_sup, (1 + cs) / (1 + b)), (ex.p_l2, (1 + cl) / (1 + b))):
            se = math.sqrt(e * (1 - e) / b)
            self.assertGreater(abs(got - e), 4 * se)

    def test_perm_size_under_equal_laws(self) -> None:
        """PERM-SIZE: 1000 records of 5 + 5 curves, rejection rate at 0.05.

        The rate has standard error ``sqrt(0.05 * 0.95 / 1000) = 0.0069`` at
        a true level of 0.05, so the band is ``rate <= 0.0776``. A test with
        a true level of 0.10 would exceed it with probability about 0.99
        (its own standard error is 0.0095). A conservative test passes the
        band by design; the power tests below show that this one is not
        trivially so.
        """
        rng = random.Random(11)
        records = 1000
        rej_sup = rej_l2 = 0
        for _ in range(records):
            r = mean_curve_permutation_test(
                process_curves(rng, 5), process_curves(rng, 5), grid=GRID
            )
            rej_sup += r.p_sup <= 0.05
            rej_l2 += r.p_l2 <= 0.05
        bound = 0.05 + 4 * math.sqrt(0.05 * 0.95 / records)
        self.assertLessEqual(rej_sup / records, bound)
        self.assertLessEqual(rej_l2 / records, bound)

    def test_perm_power_under_shifts(self) -> None:
        """PERM-POWER: a broad and a local shift are rejected far above 0.05.

        200 records of 5 + 5 curves. The rate must exceed
        ``0.05 + 4 sqrt(0.05 * 0.95 / 200) = 0.11164``; the measured rates
        are reported in the notes, not used as bounds.
        """
        records = 200
        floor = 0.05 + 4 * math.sqrt(0.05 * 0.95 / records)
        for shift in (BROAD, BUMP):
            rng = random.Random(21)
            rej_sup = rej_l2 = 0
            for _ in range(records):
                r = mean_curve_permutation_test(
                    process_curves(rng, 5, shift), process_curves(rng, 5), grid=GRID
                )
                rej_sup += r.p_sup <= 0.05
                rej_l2 += r.p_l2 <= 0.05
            self.assertGreater(rej_sup / records, floor)
            self.assertGreater(rej_l2 / records, floor)


def sample_covariance(curves: list[list[float]]) -> list[list[float]]:
    """Return the sample covariance matrix (divisor ``n - 1``) of curves.

    Args:
        curves: ``n`` rows of ``m`` values.

    Returns:
        The ``m x m`` matrix.

    """
    n, m = len(curves), len(curves[0])
    mu = [sum(c[j] for c in curves) / n for j in range(m)]
    return [
        [
            sum((c[j] - mu[j]) * (c[k] - mu[k]) for c in curves) / (n - 1)
            for k in range(m)
        ]
        for j in range(m)
    ]


def power_pairs(
    s: list[list[float]], w: list[float], count: int
) -> list[tuple[float, list[float]]]:
    """Return leading eigenpairs of ``S W`` by power iteration with deflation.

    Args:
        s: Covariance matrix.
        w: Weights.
        count: Number of eigenpairs.

    Returns:
        ``(eigenvalue, eigenvector)`` pairs with unit weighted norm, from
        the nonsymmetric matrix ``A = S W`` (not the symmetric form used by
        the code), deflated by ``A - lambda phi phi' W``.

    """
    m = len(w)
    a = [[s[j][k] * w[k] for k in range(m)] for j in range(m)]
    out: list[tuple[float, list[float]]] = []
    for _ in range(count):
        v = [1.0 + 0.1 * j for j in range(m)]
        lam = 0.0
        for _ in range(4000):
            u = [sum(a[j][k] * v[k] for k in range(m)) for j in range(m)]
            norm = math.sqrt(sum(w[j] * u[j] * u[j] for j in range(m)))
            v = [x / norm for x in u]
            new = sum(
                w[j] * v[j] * sum(a[j][k] * v[k] for k in range(m)) for j in range(m)
            )
            if abs(new - lam) < 1e-15 * abs(new):
                lam = new
                break
            lam = new
        out.append((lam, v))
        a = [[a[j][k] - lam * v[j] * v[k] * w[k] for k in range(m)] for j in range(m)]
    return out


def decaying_curves(rng: random.Random, n: int, grid: list[float]) -> list[list[float]]:
    """Return curves with score scales 1, 0.5, 0.25 and small noise.

    Args:
        rng: Random generator.
        n: Number of curves.
        grid: Grid values.

    Returns:
        ``n`` curves ``sum_k s_k xi_k f_k(t) + 0.02 e`` with three smooth
        functions.

    """
    out = []
    for _ in range(n):
        x = [rng.gauss(0, 1), rng.gauss(0, 0.5), rng.gauss(0, 0.25)]
        out.append(
            [
                1.0
                + x[0] * math.cos(math.pi * t / 2)
                + x[1] * math.sin(math.pi * t)
                + x[2] * (t * t - 0.3)
                + 0.02 * rng.gauss(0, 1)
                for t in grid
            ]
        )
    return out


UNEQUAL = [0.0, 0.1, 0.3, 0.45, 0.6, 0.65, 0.9, 1.0]


class TestWeightedComponents(unittest.TestCase):
    """The weighted eigenproblem against dense and exact routes."""

    def test_fpca_dense_power_iteration(self) -> None:
        """FPCA-DENSE: eigenpairs on an unequal grid by power iteration."""
        rng = random.Random(6)
        curves = decaying_curves(rng, 14, UNEQUAL)
        res = functional_pca(curves, grid=UNEQUAL)
        w = trapezoid(UNEQUAL)
        s = sample_covariance(curves)
        pairs = power_pairs(s, w, 3)
        for k, (lam, vec) in enumerate(pairs):
            self.assertAlmostEqual(
                res.eigenvalues[k], lam, delta=1e-8 * lam, msg=f"eigenvalue {k}"
            )
            phi = res.components[k]
            inner = sum(wj * a * b for wj, a, b in zip(w, phi, vec, strict=True))
            self.assertAlmostEqual(abs(inner), 1.0, delta=1e-8)
        # the eigen equation S W phi = lambda phi for every component
        m = len(UNEQUAL)
        for lam, phi in zip(res.eigenvalues, res.components, strict=True):
            for j in range(m):
                lhs = sum(s[j][k] * w[k] * phi[k] for k in range(m))
                self.assertAlmostEqual(lhs, lam * phi[j], delta=1e-9)
        # the weighted Gram matrix is the identity
        for a, pa in enumerate(res.components):
            for b, pb in enumerate(res.components):
                g = sum(wj * x * y for wj, x, y in zip(w, pa, pb, strict=True))
                self.assertAlmostEqual(g, 1.0 if a == b else 0.0, delta=1e-10)
        trace = sum(s[j][j] * w[j] for j in range(m))
        self.assertAlmostEqual(res.total_variance, trace, delta=1e-12 * trace)
        self.assertAlmostEqual(sum(res.eigenvalues), trace, delta=1e-10 * trace)
        self.assertAlmostEqual(sum(res.fractions), 1.0, delta=1e-10)
        self.assertAlmostEqual(res.cumulative_fractions[-1], 1.0, delta=1e-10)
        for k in range(3):
            self.assertAlmostEqual(
                res.fractions[k], res.eigenvalues[k] / trace, delta=1e-12
            )

    def test_fpca_dense_arbitrary_weights(self) -> None:
        """FPCA-DENSE: Simpson weights of a uniform grid, power iteration."""
        grid = [i / 6 for i in range(7)]
        simpson = [1, 4, 2, 4, 2, 4, 1]
        w = [x / 18 for x in simpson]
        rng = random.Random(7)
        curves = decaying_curves(rng, 12, grid)
        res = functional_pca(curves, grid=grid, weights=w)
        self.assertEqual(res.weights, tuple(w))
        s = sample_covariance(curves)
        for k, (lam, vec) in enumerate(power_pairs(s, w, 3)):
            self.assertAlmostEqual(res.eigenvalues[k], lam, delta=1e-8 * lam)
            inner = sum(
                wj * a * b for wj, a, b in zip(w, res.components[k], vec, strict=True)
            )
            self.assertAlmostEqual(abs(inner), 1.0, delta=1e-8)

    def test_fpca_scale_of_weights(self) -> None:
        """FPCA-SCALE: ``W -> 4 W`` gives ``4 lambda`` and ``phi / 2``."""
        rng = random.Random(8)
        curves = decaying_curves(rng, 10, UNEQUAL)
        w = trapezoid(UNEQUAL)
        a = functional_pca(curves, grid=UNEQUAL, weights=w)
        b = functional_pca(curves, grid=UNEQUAL, weights=[4 * x for x in w])
        self.assertEqual(len(a.eigenvalues), len(b.eigenvalues))
        for la, lb in zip(a.eigenvalues, b.eigenvalues, strict=True):
            self.assertAlmostEqual(lb, 4 * la, delta=1e-9 * la)
        for pa, pb in zip(a.components[:3], b.components[:3], strict=True):
            for x, y in zip(pa, pb, strict=True):
                self.assertAlmostEqual(y, x / 2, delta=1e-8)
        for ra, rb in zip(a.scores, b.scores, strict=True):
            for x, y in zip(ra[:3], rb[:3], strict=True):
                self.assertAlmostEqual(y, 2 * x, delta=1e-8 * (1 + abs(x)))
        for fa, fb in zip(a.fractions, b.fractions, strict=True):
            self.assertAlmostEqual(fa, fb, delta=1e-10)

    def test_fpca_known_orthonormal_functions(self) -> None:
        """FPCA-KNOWN: curves from known functions, Hadamard scores, no noise.

        Three functions are made orthonormal in the weighted inner product of
        an unequal grid by Gram-Schmidt of ``1, t, t^2``. The scores are
        ``sigma_k h_ik`` for columns ``h`` of the 16 x 16 Sylvester Hadamard
        matrix, which have mean zero and are orthogonal with squared norm
        16, so the sample covariance is exactly ``sum_k lambda_k phi_k
        phi_k'`` with ``lambda_k = sigma_k^2 16 / 15``.
        """
        w = trapezoid(UNEQUAL)
        basis: list[list[float]] = []
        for p in range(3):
            f = [t**p for t in UNEQUAL]
            for g in basis:
                c = sum(wj * a * b for wj, a, b in zip(w, f, g, strict=True))
                f = [a - c * b for a, b in zip(f, g, strict=True)]
            nrm = math.sqrt(sum(wj * a * a for wj, a in zip(w, f, strict=True)))
            basis.append([a / nrm for a in f])
        had = [[1]]
        while len(had) < 16:
            had = [r + r for r in had] + [r + [-x for x in r] for r in had]
        cols = [1, 2, 4]
        sig = [3.0, 1.5, 0.7]
        ybar = [2.0 + 0.5 * t for t in UNEQUAL]
        curves = [
            [
                ybar[j] + sum(sig[k] * had[i][cols[k]] * basis[k][j] for k in range(3))
                for j in range(len(UNEQUAL))
            ]
            for i in range(16)
        ]
        res = functional_pca(curves, grid=UNEQUAL)
        self.assertEqual(len(res.eigenvalues), 3)
        lam = [s * s * 16 / 15 for s in sig]
        for got, want in zip(res.eigenvalues, lam, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-10 * want)
        total = sum(lam)
        for got, want in zip(res.fractions, lam, strict=True):
            self.assertAlmostEqual(got, want / total, delta=1e-10)
        self.assertAlmostEqual(res.total_variance, total, delta=1e-10 * total)
        for k in range(3):
            phi = res.components[k]
            inner = sum(wj * a * b for wj, a, b in zip(w, phi, basis[k], strict=True))
            sign = 1.0 if inner > 0 else -1.0
            self.assertAlmostEqual(abs(inner), 1.0, delta=1e-10)
            for a, b in zip(phi, basis[k], strict=True):
                self.assertAlmostEqual(a, sign * b, delta=1e-9)
            for i in range(16):
                self.assertAlmostEqual(
                    res.scores[i][k],
                    sign * sig[k] * had[i][cols[k]],
                    delta=1e-9,
                )
        self.assertEqual(res.components_for(0.5), 1)
        self.assertEqual(res.components_for(0.9), 2)
        self.assertEqual(res.components_for(1.0), 3)
        for i, row in enumerate(res.reconstruct()):
            for a, b in zip(row, curves[i], strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10)

    def test_fpca_reconstruction_and_truncation(self) -> None:
        """FPCA-RECON: all components return the data, truncation is exact."""
        rng = random.Random(9)
        for n in (6, 14):
            curves = decaying_curves(rng, n, UNEQUAL)
            res = functional_pca(curves, grid=UNEQUAL)
            w = trapezoid(UNEQUAL)
            rank = len(res.eigenvalues)
            self.assertEqual(rank, min(n - 1, len(UNEQUAL)))
            for row, orig in zip(res.reconstruct(), curves, strict=True):
                for a, b in zip(row, orig, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-10)
            for k in range(rank + 1):
                rec = res.reconstruct(k)
                direct = sum(
                    sum(
                        wj * (a - b) ** 2 for wj, a, b in zip(w, orig, row, strict=True)
                    )
                    for orig, row in zip(curves, rec, strict=True)
                ) / (n - 1)
                tail = res.total_variance - sum(res.eigenvalues[:k])
                self.assertAlmostEqual(direct, tail, delta=1e-8 * res.total_variance)
                self.assertAlmostEqual(
                    res.truncation_error(k), tail, delta=1e-12 * res.total_variance
                )
            self.assertAlmostEqual(
                res.truncation_error(rank), 0.0, delta=1e-10 * res.total_variance
            )
        self.assertEqual(res.reconstruct(0)[0], res.mean)
        with self.assertRaises(ValueError):
            res.reconstruct(rank + 1)
        with self.assertRaises(ValueError):
            res.truncation_error(-1)

    def test_fpca_default_weights_are_trapezoid(self) -> None:
        """FPCA-DEFAULT: ``weights=None`` equals explicit trapezoid weights."""
        rng = random.Random(10)
        curves = decaying_curves(rng, 14, UNEQUAL)
        a = functional_pca(curves, grid=UNEQUAL)
        b = functional_pca(curves, grid=UNEQUAL, weights=trapezoid(UNEQUAL))
        self.assertEqual(len(a.eigenvalues), len(b.eigenvalues))
        for x, y in zip(a.eigenvalues, b.eigenvalues, strict=True):
            self.assertAlmostEqual(x, y, delta=1e-13 * y)
        for pa, pb in zip(a.components, b.components, strict=True):
            for x, y in zip(pa, pb, strict=True):
                self.assertAlmostEqual(x, y, delta=1e-12)
        for x, y in zip(a.weights, trapezoid(UNEQUAL), strict=True):
            self.assertAlmostEqual(x, y, delta=1e-15)

    def test_fpca_sign_and_transform_with_weights(self) -> None:
        """FPCA-SIGN: largest entry positive; ``transform`` equals the scores."""
        rng = random.Random(12)
        w = [0.05 + 1.9 * rng.random() for _ in UNEQUAL]
        curves = decaying_curves(rng, 11, UNEQUAL)
        res = functional_pca(curves, grid=UNEQUAL, weights=w)
        for phi in res.components:
            peak = max(abs(v) for v in phi)
            first = next(v for v in phi if abs(v) >= peak * (1 - 1e-9))
            self.assertGreater(first, 0.0)
        back = res.transform(curves)
        for ra, rb in zip(back, res.scores, strict=True):
            for x, y in zip(ra, rb, strict=True):
                self.assertAlmostEqual(x, y, delta=1e-10)

    def test_fpca_components_for_truncated(self) -> None:
        """FPCA-TRUNC: a truncated result refuses a target it cannot reach."""
        rng = random.Random(13)
        curves = decaying_curves(rng, 8, GRID)
        full = functional_pca(curves, grid=GRID)
        cut = functional_pca(curves, grid=GRID, n_components=1)
        self.assertLess(cut.cumulative_fractions[0], 0.99)
        self.assertEqual(cut.rank, full.rank)
        with self.assertRaisesRegex(ValueError, "retain more components"):
            cut.components_for(0.99)
        self.assertEqual(cut.components_for(cut.cumulative_fractions[0] - 1e-6), 1)
        self.assertEqual(full.components_for(0.99), 2)
        # the default tolerance keeps every component of the rank, so a
        # target of 1 is reached to rounding and returns the rank
        self.assertEqual(full.components_for(1.0), len(full.eigenvalues))
        # a large tolerance drops eigenvalues: a target the retained components
        # miss by more than 1e-9 is refused, a miss of 5e-10 is rounding
        tight = functional_pca(curves, grid=GRID, tolerance=1e-3)
        self.assertLess(tight.rank, full.rank)
        last = tight.cumulative_fractions[-1]
        self.assertLess(last, 1 - 1e-12)
        with self.assertRaisesRegex(ValueError, "retain more components"):
            tight.components_for(1.0)
        self.assertEqual(tight.components_for(last + 5e-10), len(tight.eigenvalues))
        with self.assertRaisesRegex(ValueError, "retain more components"):
            tight.components_for(last + 1e-6)

    def test_fpca_refusals(self) -> None:
        """FPCA-DENSE: invalid input is refused with a reason."""
        ok = [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [0.5, 0.7, 0.1]]
        with self.assertRaisesRegex(ValueError, "weights must be positive"):
            functional_pca(ok, weights=[1.0, 0.0, 1.0])
        with self.assertRaisesRegex(ValueError, "weights must be positive"):
            functional_pca(ok, weights=[1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "all curves are equal"):
            functional_pca([[1.0, 2.0, 3.0]] * 3)
        with self.assertRaisesRegex(ValueError, "numerical rank"):
            functional_pca(ok, n_components=3)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            functional_pca(ok, tolerance=1.0)
        with self.assertRaisesRegex(ValueError, "at least 2"):
            functional_pca(ok[:1])
        one = functional_pca(ok, n_components=1)
        self.assertEqual(len(one.components), 1)
        with self.assertRaises(ValueError):
            one.components_for(0.0)


if __name__ == "__main__":
    unittest.main()
