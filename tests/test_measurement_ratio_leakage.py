"""Ratio noninferiority score test and the permutation test for leakage.

No roadmap fixture covers this package and no source read prints either
test, so the oracles are independent routes written in this file, named
without the ``FX-`` prefix:

- RATIO-MLE: the constrained estimates against bisection on the derivative
  of the log-likelihood and a golden-section search of the likelihood;
- RATIO-RAO: the score statistic against the Rao score ``s' I^-1 s`` built
  from the log-likelihood derivatives and from central differences;
- RATIO-ONE: ``theta0 = 1`` against the pooled two-sample statistic, the
  Pearson chi-square and the difference score test at a zero difference;
- RATIO-TINY: a 1 x 1 table solved by hand (``z = 2``, size ``1/8``);
- RATIO-SIZE: the exact size against a second enumeration with its own
  statistic and binomial probabilities, and against simulation;
- LEAK-RANK: distinct errors give the uniform distribution of ranks;
- LEAK-DP: the exact p-value against a subset-sum dynamic program;
- LEAK-SIZE and LEAK-POWER: exact size and power by full enumeration of a
  small discrete design, and seeded simulation within four MCSE.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction
from itertools import combinations, product

from probstat.measurement import (
    LeakagePermutationResult,
    leakage_permutation_test,
    ratio_noninferiority_test,
    ratio_test_size,
    restricted_proportions,
    restricted_ratio_proportions,
)

Z975 = 1.959963984540054


# ---------------------------------------------------------- ratio oracles


def xlogy(k: float, p: float) -> float:
    """Return ``k log p`` with ``0 log 0 = 0``.

    Args:
        k: Count.
        p: Probability.

    Returns:
        The product, ``-inf`` for ``k > 0`` and ``p = 0``.

    References:
        [EQ-MEAS-INT-060]. No mathematical equation is evaluated.

    """
    if k == 0:
        return 0.0
    return -math.inf if p <= 0.0 else k * math.log(p)


def loglik_line(x1: int, n1: int, x2: int, n2: int, theta: float, p: float) -> float:
    """Return the log-likelihood on the line ``p1 = theta p``.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        theta: Ratio.
        p: Control proportion.

    Returns:
        The two-binomial log-likelihood up to a constant.

    References:
        [EQ-MEAS-INT-060].

    """
    p1 = theta * p
    return xlogy(x1, p1) + xlogy(n1 - x1, 1 - p1) + xlogy(x2, p) + xlogy(n2 - x2, 1 - p)


def two_loglik(x1: int, n1: int, x2: int, n2: int, a: float, b: float) -> float:
    """Return the two-binomial log-likelihood at ``(a, b)``.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        a: Proportion of group one.
        b: Proportion of group two.

    Returns:
        The log-likelihood up to a constant.

    References:
        [EQ-MEAS-INT-061].

    """
    return xlogy(x1, a) + xlogy(n1 - x1, 1 - a) + xlogy(x2, b) + xlogy(n2 - x2, 1 - b)


def bisect_mle(x1: int, n1: int, x2: int, n2: int, theta: float) -> float:
    """Return the control proportion by bisection on the derivative.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        theta: Ratio.

    Returns:
        The maximizer of the concave log-likelihood on ``[0, min(1, 1/theta)]``.

    References:
        [EQ-MEAS-INT-060].

    """
    top = min(1.0, 1.0 / theta)
    lo, hi = 0.0, top
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mid <= lo or mid >= hi:
            break
        d = (
            (x1 + x2) / mid
            - theta * (n1 - x1) / (1 - theta * mid)
            - (n2 - x2) / (1 - mid)
        )
        if d > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def golden_mle(x1: int, n1: int, x2: int, n2: int, theta: float) -> float:
    """Return the control proportion by golden-section search.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        theta: Ratio.

    Returns:
        The maximizer of the log-likelihood on ``[0, min(1, 1/theta)]``.

    References:
        [EQ-MEAS-INT-060].

    """
    g = (math.sqrt(5.0) - 1.0) / 2.0
    lo, hi = 0.0, min(1.0, 1.0 / theta)
    c, d = hi - g * (hi - lo), lo + g * (hi - lo)
    fc, fd = (loglik_line(x1, n1, x2, n2, theta, t) for t in (c, d))
    for _ in range(120):
        if fc > fd:
            hi, d, fd = d, c, fc
            c = hi - g * (hi - lo)
            fc = loglik_line(x1, n1, x2, n2, theta, c)
        else:
            lo, c, fc = c, d, fd
            d = lo + g * (hi - lo)
            fd = loglik_line(x1, n1, x2, n2, theta, d)
    return 0.5 * (lo + hi)


def own_z(x1: int, n1: int, x2: int, n2: int, theta: float) -> float:
    """Return the score statistic from the bisection estimate.

    Args:
        x1: Responders in group one.
        n1: Size of group one.
        x2: Responders in group two.
        n2: Size of group two.
        theta: Ratio.

    Returns:
        ``(p1_hat - theta p2_hat) / sqrt(v0)``, zero when ``v0`` vanishes
        with the numerator.

    References:
        [EQ-MEAS-INT-061].

    """
    if x1 + x2 == 0:
        return 0.0
    p2 = bisect_mle(x1, n1, x2, n2, theta)
    p1 = min(1.0, theta * p2)
    v0 = p1 * (1 - p1) / n1 + theta**2 * p2 * (1 - p2) / n2
    num = x1 / n1 - theta * x2 / n2
    if v0 < 1e-300:
        return 0.0 if abs(num) < 1e-14 else math.copysign(math.inf, num)
    return num / math.sqrt(v0)


def binom_pmf(n: int, k: int, p: float) -> float:
    """Return a binomial probability from ``math.comb``.

    Args:
        n: Trials.
        k: Successes.
        p: Success probability.

    Returns:
        ``C(n, k) p^k (1-p)^(n-k)``.

    References:
        [EQ-MEAS-INT-062].

    """
    return math.comb(n, k) * p**k * (1.0 - p) ** (n - k)


class RatioEstimateTests(unittest.TestCase):
    """RATIO-MLE: the constrained estimates against two searches."""

    def test_ratio_mle_bisection_all_tables(self) -> None:
        """Every table of two small groups matches bisection to 1e-10."""
        worst = 0.0
        for theta in (0.4, 0.8, 1.0, 1.6):
            for x1, x2 in product(range(10), range(13)):
                p1, p2 = restricted_ratio_proportions(x1, 9, x2, 12, theta)
                if x1 + x2 == 0:
                    ref = 0.0
                else:
                    ref = bisect_mle(x1, 9, x2, 12, theta)
                worst = max(worst, abs(p2 - ref), abs(p1 - min(1.0, theta * ref)))
        self.assertLess(worst, 1e-10)

    def test_ratio_mle_golden_search(self) -> None:
        """The estimate agrees with a golden-section search within 1e-6."""
        for theta, x1, x2 in ((0.8, 3, 7), (0.5, 5, 4), (1.0, 6, 6), (2.0, 2, 3)):
            p1, p2 = restricted_ratio_proportions(x1, 9, x2, 12, theta)
            ref = golden_mle(x1, 9, x2, 12, theta)
            self.assertAlmostEqual(p2, ref, delta=1e-6)
            self.assertAlmostEqual(p1, theta * ref, delta=1e-6)

    def test_ratio_mle_is_at_least_as_likely_as_neighbours(self) -> None:
        """No point on the line has a larger likelihood than the estimate."""
        x1, x2, theta = 4, 9, 0.7
        _, p2 = restricted_ratio_proportions(x1, 10, x2, 15, theta)
        best = loglik_line(x1, 10, x2, 15, theta, p2)
        for i in range(1, 200):
            self.assertLessEqual(
                loglik_line(x1, 10, x2, 15, theta, i / 200.0), best + 1e-12
            )

    def test_ratio_mle_boundary_tables(self) -> None:
        """All-failure and all-success tables sit on the boundary."""
        self.assertEqual(restricted_ratio_proportions(0, 5, 0, 7, 0.8), (0.0, 0.0))
        p1, p2 = restricted_ratio_proportions(5, 5, 7, 7, 0.8)
        self.assertAlmostEqual(p2, 1.0, delta=1e-15)
        self.assertAlmostEqual(p1, 0.8, delta=1e-15)
        p1, p2 = restricted_ratio_proportions(5, 5, 7, 7, 1.0)
        self.assertEqual((p1, p2), (1.0, 1.0))

    def test_ratio_mle_validation(self) -> None:
        """Invalid counts and ratios are refused."""
        for args in ((1, 5, 1, 5, 0.0), (1, 5, 1, 5, math.inf), (6, 5, 1, 5, 0.5)):
            with self.assertRaises(ValueError):
                restricted_ratio_proportions(*args)


class RatioScoreTests(unittest.TestCase):
    """RATIO-RAO, RATIO-ONE and RATIO-TINY."""

    def test_ratio_rao_score_identity(self) -> None:
        """``z^2`` equals ``s' I^-1 s`` at the constrained estimate."""
        for theta, x1, n1, x2, n2 in (
            (0.8, 14, 40, 22, 40),
            (0.6, 7, 30, 18, 25),
            (1.0, 9, 20, 15, 22),
            (1.5, 12, 25, 6, 20),
        ):
            res = ratio_noninferiority_test(
                x1, n1, x2, n2, theta, higher_is_better=theta <= 1.0
            )
            p1, p2 = res.restricted_test, res.restricted_control
            s1 = x1 / p1 - (n1 - x1) / (1 - p1)
            s2 = x2 / p2 - (n2 - x2) / (1 - p2)
            info1 = n1 / (p1 * (1 - p1))
            info2 = n2 / (p2 * (1 - p2))
            rao = s1 * s1 / info1 + s2 * s2 / info2
            self.assertAlmostEqual(res.z**2 / rao, 1.0, delta=1e-9)
            # the same score from central differences of the likelihood
            h = 1e-6

            f1 = (
                two_loglik(x1, n1, x2, n2, p1 + h, p2)
                - two_loglik(x1, n1, x2, n2, p1 - h, p2)
            ) / (2 * h)
            f2 = (
                two_loglik(x1, n1, x2, n2, p1, p2 + h)
                - two_loglik(x1, n1, x2, n2, p1, p2 - h)
            ) / (2 * h)
            rao_fd = f1 * f1 / info1 + f2 * f2 / info2
            self.assertAlmostEqual(res.z**2 / rao_fd, 1.0, delta=1e-5)
            # the scores are proportional to the gradient of the constraint
            self.assertAlmostEqual(s2 / s1, -theta, delta=1e-8)

    def test_ratio_margin_one_equals_pooled_statistic(self) -> None:
        """``theta0 = 1``: the pooled statistic, Pearson and the difference."""
        for x1, n1, x2, n2 in ((15, 40, 12, 40), (3, 17, 9, 23), (20, 30, 11, 14)):
            res = ratio_noninferiority_test(x1, n1, x2, n2, 1.0)
            pbar = (x1 + x2) / (n1 + n2)
            pooled = (x1 / n1 - x2 / n2) / math.sqrt(
                pbar * (1 - pbar) * (1 / n1 + 1 / n2)
            )
            self.assertAlmostEqual(res.z / pooled, 1.0, delta=1e-12)
            total = n1 + n2
            table = ((x1, n1 - x1), (x2, n2 - x2))
            col = (x1 + x2, total - x1 - x2)
            rows = (n1, n2)
            chi2 = sum(
                (table[i][j] - rows[i] * col[j] / total) ** 2
                / (rows[i] * col[j] / total)
                for i in range(2)
                for j in range(2)
            )
            self.assertAlmostEqual(res.z**2 / chi2, 1.0, delta=1e-12)
            q1, q2 = restricted_proportions(x1, n1, x2, n2, 0.0)
            self.assertAlmostEqual(res.restricted_test, q1, delta=1e-9)
            self.assertAlmostEqual(res.restricted_control, q2, delta=1e-9)
            self.assertAlmostEqual(res.restricted_test, pbar, delta=1e-12)

    def test_ratio_margin_near_one_is_continuous(self) -> None:
        """A margin ratio of ``1 - 1e-9`` gives the pooled statistic."""
        a = ratio_noninferiority_test(15, 40, 12, 40, 1.0)
        b = ratio_noninferiority_test(15, 40, 12, 40, 1.0 - 1e-9)
        self.assertAlmostEqual(a.z, b.z, delta=1e-7)

    def test_ratio_tiny_table_by_hand(self) -> None:
        """RATIO-TINY: ``(1, 0)`` with ``n = 1`` and ``theta = 1/2``.

        The quadratic ``p^2 - 2.5 p + 1 = 0`` has the root ``1/2``, so the
        constrained estimates are ``(1/4, 1/2)``, ``v0 = 1/4`` and ``z = 2``.
        """
        res = ratio_noninferiority_test(1, 1, 0, 1, 0.5)
        self.assertAlmostEqual(res.restricted_control, 0.5, delta=1e-15)
        self.assertAlmostEqual(res.restricted_test, 0.25, delta=1e-15)
        self.assertAlmostEqual(res.variance_null, 0.25, delta=1e-15)
        self.assertAlmostEqual(res.z, 2.0, delta=1e-14)
        self.assertTrue(res.noninferior)
        self.assertAlmostEqual(res.p_value, 0.022750131948179195, delta=1e-12)
        for (x1, x2), z in {(1, 1): 1.0, (0, 1): -1.0, (0, 0): 0.0}.items():
            r = ratio_noninferiority_test(x1, 1, x2, 1, 0.5)
            self.assertAlmostEqual(r.z, z, delta=1e-14)
            self.assertFalse(r.noninferior)

    def test_ratio_statistic_against_independent_bisection(self) -> None:
        """The statistic equals the one built from the bisection estimate."""
        worst = 0.0
        for theta in (0.5, 0.9):
            for x1, x2 in product(range(1, 9), range(1, 11)):
                z = ratio_noninferiority_test(x1, 8, x2, 10, theta).z
                worst = max(worst, abs(z - own_z(x1, 8, x2, 10, theta)))
        self.assertLess(worst, 1e-9)

    def test_ratio_lower_is_better(self) -> None:
        """Adverse events: rejection needs a small statistic."""
        res = ratio_noninferiority_test(2, 100, 6, 100, 1.5, higher_is_better=False)
        ref = own_z(2, 100, 6, 100, 1.5)
        self.assertAlmostEqual(res.z, ref, delta=1e-9)
        self.assertTrue(res.noninferior)
        self.assertAlmostEqual(
            res.p_value, 0.5 * math.erfc(-res.z / math.sqrt(2.0)), delta=1e-12
        )
        worse = ratio_noninferiority_test(12, 50, 6, 50, 1.5, higher_is_better=False)
        self.assertFalse(worse.noninferior)

    def test_ratio_degenerate_and_validation(self) -> None:
        """Corner tables are flagged and bad inputs refused."""
        res = ratio_noninferiority_test(0, 10, 0, 10, 0.8)
        self.assertEqual(res.z, 0.0)
        self.assertTrue(res.notes)
        self.assertTrue(math.isnan(res.ratio))
        self.assertEqual(ratio_noninferiority_test(3, 10, 0, 10, 0.8).ratio, math.inf)
        with self.assertRaises(ValueError):
            ratio_noninferiority_test(5, 10, 5, 10, 1.2)
        with self.assertRaises(ValueError):
            ratio_noninferiority_test(5, 10, 5, 10, 0.8, higher_is_better=False)
        with self.assertRaises(ValueError):
            ratio_noninferiority_test(5, 10, 5, 10, 0.8, alpha=0.6)
        with self.assertRaises(ValueError):
            ratio_noninferiority_test(5, 10, 12, 10, 0.8)


class RatioSizeTests(unittest.TestCase):
    """RATIO-TINY and RATIO-SIZE."""

    def test_ratio_size_tiny_table_is_one_eighth(self) -> None:
        """The region is ``{(1, 0)}``; the size is ``max p1 (1 - p2) = 1/8``."""
        res = ratio_test_size(1, 1, 0.5)
        self.assertEqual(res.rejection_region, ((1, 0),))
        self.assertAlmostEqual(res.size, 0.125, delta=1e-15)
        self.assertAlmostEqual(res.p_control, 0.5, delta=1e-15)
        self.assertAlmostEqual(res.p_test, 0.25, delta=1e-15)
        self.assertTrue(res.on_boundary)

    def test_ratio_size_against_second_enumeration(self) -> None:
        """Region and size equal an enumeration with its own statistic."""
        n1, n2, theta, alpha = 12, 12, 0.8, 0.025
        res = ratio_test_size(
            n1, n2, theta, alpha=alpha, boundary_points=200, interior_grid=10
        )
        zc = 1.959963984540054
        region = {
            (x1, x2)
            for x1 in range(n1 + 1)
            for x2 in range(n2 + 1)
            if own_z(x1, n1, x2, n2, theta) > zc
        }
        self.assertGreater(res.min_gap, 1e-6)
        self.assertEqual(set(res.rejection_region), region)

        def prob(p1: float, p2: float) -> float:
            return math.fsum(
                binom_pmf(n1, a, p1) * binom_pmf(n2, b, p2) for a, b in region
            )

        pts = [(min(1.0, theta * i / 200), i / 200) for i in range(1, 201)]
        best = max(prob(*pt) for pt in pts)
        self.assertAlmostEqual(res.boundary_size / best, 1.0, delta=1e-12)
        inner = [
            prob(i / 10, j / 10)
            for i in range(11)
            for j in range(1, 11)
            if i / 10 < theta * j / 10 - 1e-12
        ]
        self.assertAlmostEqual(res.interior_size / max(inner), 1.0, delta=1e-12)
        self.assertGreaterEqual(res.size, max(res.boundary_size, res.interior_size))

    def test_ratio_size_report_and_simulation(self) -> None:
        """The maximum size at ``(20, 20)`` and its simulation within 4 MCSE."""
        res = ratio_test_size(20, 20, 0.8)
        self.assertGreater(res.size, 0.0)
        self.assertGreater(res.boundary_size, res.interior_size)
        rng = random.Random(20261203)
        region = set(res.rejection_region)
        reps = 40000
        hits = 0
        for _ in range(reps):
            x1 = sum(rng.random() < res.p_test for _ in range(20))
            x2 = sum(rng.random() < res.p_control for _ in range(20))
            hits += (x1, x2) in region
        mcse = math.sqrt(res.size * (1 - res.size) / reps)
        self.assertLess(abs(hits / reps - res.size), 4 * mcse)

    def test_ratio_size_margin_one_matches_pooled_region(self) -> None:
        """At ``theta0 = 1`` the region is the pooled-z region."""
        res = ratio_test_size(10, 14, 1.0)
        region = set()
        for x1, x2 in product(range(11), range(15)):
            pbar = (x1 + x2) / 24
            if pbar in (0.0, 1.0):
                continue
            z = (x1 / 10 - x2 / 14) / math.sqrt(pbar * (1 - pbar) * (1 / 10 + 1 / 14))
            if z > Z975:
                region.add((x1, x2))
        self.assertEqual(set(res.rejection_region), region)

    def test_ratio_size_lower_is_better(self) -> None:
        """The adverse-event version rejects for small statistics."""
        res = ratio_test_size(12, 12, 1.5, higher_is_better=False, boundary_points=100)
        region = {
            (x1, x2)
            for x1 in range(13)
            for x2 in range(13)
            if own_z(x1, 12, x2, 12, 1.5) < -Z975
        }
        self.assertEqual(set(res.rejection_region), region)
        self.assertGreater(res.size, 0.0)
        self.assertTrue(res.interior_size >= 0.0)

    def test_ratio_size_validation(self) -> None:
        """Bad grids are refused."""
        with self.assertRaises(ValueError):
            ratio_test_size(5, 5, 0.8, boundary_points=1)
        with self.assertRaises(ValueError):
            ratio_test_size(0, 5, 0.8)


# --------------------------------------------------------- leakage oracles


def dp_count_le(values: list[int], k: int, bound: int) -> int:
    """Count the ``k``-subsets whose sum is at most ``bound``.

    Args:
        values: Integer values.
        k: Subset size.
        bound: Sum bound.

    Returns:
        The count, by a dynamic program over (size, sum).

    References:
        [EQ-MEAS-INT-064].

    """
    table: list[dict[int, int]] = [{} for _ in range(k + 1)]
    table[0][0] = 1
    for v in values:
        for j in range(k, 0, -1):
            for s, c in list(table[j - 1].items()):
                table[j][s + v] = table[j].get(s + v, 0) + c
    return sum(c for s, c in table[k].items() if s <= bound)


def library_p(means: list[float], seen: list[bool]) -> float:
    """Return the library p-value for one group per record.

    Args:
        means: Group errors (one record per group).
        seen: Whether each group occurs in training.

    Returns:
        The exact one-sided p-value.

    References:
        [EQ-MEAS-INT-064].

    """
    groups = list(range(len(means)))
    train = [g for g, s in zip(groups, seen, strict=True) if s]
    return leakage_permutation_test(means, groups, train).p_value


class LeakageExactTests(unittest.TestCase):
    """LEAK-RANK, LEAK-DP and the exact size."""

    def test_leak_rank_is_uniform_for_distinct_sums(self) -> None:
        """Distinct errors: every assignment has a different rank ``j / C``."""
        errors = [float(2**i) for i in range(8)]
        k = 3
        pvals = []
        for idx in combinations(range(8), k):
            seen = [i in idx for i in range(8)]
            pvals.append(library_p(errors, seen))
        n_all = math.comb(8, k)
        self.assertEqual(sorted(pvals), [j / n_all for j in range(1, n_all + 1)])
        # exact size at a level that is a multiple of 1 / C(8, 3)
        for j in (1, 2, 5, 11):
            size = Fraction(sum(1 for p in pvals if p <= j / n_all + 1e-12), n_all)
            self.assertEqual(size, Fraction(j, n_all))

    def test_leak_dp_matches_enumeration_with_ties(self) -> None:
        """Integer errors with ties: the p-value equals a subset-sum program."""
        rng = random.Random(7)
        for g, k in ((10, 4), (9, 2), (11, 6)):
            values = [rng.randint(0, 5) for _ in range(g)]
            seen = [i < k for i in range(g)]
            s_obs = sum(v for v, s in zip(values, seen, strict=True) if s)
            expected = dp_count_le(values, k, s_obs) / math.comb(g, k)
            self.assertEqual(library_p([float(v) for v in values], seen), expected)

    def test_leak_exact_size_discrete_errors(self) -> None:
        """LEAK-SIZE: iid errors on ``{0, 1, 2}``, ``G = 8``, ``k = 4``.

        The size is the exact probability of ``p <= alpha`` over all
        ``3^8`` error vectors; ties make it at most ``alpha``.
        """
        g, k = 8, 4
        seen = [i < k for i in range(g)]
        pvals = []
        for outcome in product(range(3), repeat=g):
            pvals.append(library_p([float(v) for v in outcome], seen))
        weight = Fraction(1, 3**g)
        for alpha in (Fraction(1, 20), Fraction(1, 10), Fraction(1, 4)):
            size = sum(weight for p in pvals if p <= float(alpha) + 1e-12)
            self.assertLessEqual(size, alpha)
            self.assertGreater(size, 0)

    def test_leak_exact_power_and_size_discrete_design(self) -> None:
        """LEAK-POWER: Bernoulli group errors, exact against seeded simulation.

        Seen groups err with probability 0.1 and unseen with 0.9 (leaky) or
        both 0.45 (clean); ``G = 8``, ``k = 4``, level 0.05.
        """
        g, k, alpha = 8, 4, 0.05
        seen = [i < k for i in range(g)]
        cache: dict[tuple[int, ...], float] = {}
        for outcome in product((0, 1), repeat=g):
            cache[outcome] = library_p([float(v) for v in outcome], seen)

        def exact(prob_seen: float, prob_unseen: float) -> float:
            total = 0.0
            for outcome, p in cache.items():
                if p > alpha + 1e-12:
                    continue
                w = 1.0
                for v, s in zip(outcome, seen, strict=True):
                    q = prob_seen if s else prob_unseen
                    w *= q if v else 1 - q
                total += w
            return total

        def simulate(prob_seen: float, prob_unseen: float, seed: int) -> float:
            rng = random.Random(seed)
            reps = 4000
            hits = 0
            for _ in range(reps):
                outcome = tuple(
                    int(rng.random() < (prob_seen if s else prob_unseen)) for s in seen
                )
                hits += cache[outcome] <= alpha + 1e-12
            return hits / reps

        for ps, pu, seed in ((0.1, 0.9, 11), (0.45, 0.45, 12)):
            ex = exact(ps, pu)
            sim = simulate(ps, pu, seed)
            mcse = math.sqrt(ex * (1 - ex) / 4000)
            self.assertLess(abs(sim - ex), 4 * mcse)
            if ps == pu:
                self.assertLessEqual(ex, alpha)
            else:
                self.assertGreater(ex, 0.4)

    def test_leak_record_level_aggregation(self) -> None:
        """Several records per group are averaged; exact comparison in rationals."""
        errors = [Fraction(v, 4) for v in (3, 5, 1, 9, 2, 2, 7, 7, 7, 4, 6, 0, 8)]
        groups = ["a", "a", "b", "b", "b", "c", "d", "d", "e", "e", "f", "g", "g"]
        train = ["b", "e", "x", "y"]
        res = leakage_permutation_test([float(e) for e in errors], groups, train)
        sums: dict[str, list[Fraction]] = {}
        for e, g in zip(errors, groups, strict=True):
            sums.setdefault(g, []).append(e)
        means = {g: sum(v) / len(v) for g, v in sums.items()}
        seen = [g for g in means if g in train]
        unseen = [g for g in means if g not in train]
        stat = sum(means[g] for g in seen) / len(seen) - sum(
            means[g] for g in unseen
        ) / len(unseen)
        self.assertAlmostEqual(res.statistic, float(stat), delta=1e-14)
        s_obs = sum(means[g] for g in seen)
        count = sum(
            1
            for idx in combinations(list(means), len(seen))
            if sum(means[g] for g in idx) <= s_obs
        )
        self.assertEqual(res.p_value, count / math.comb(len(means), len(seen)))
        self.assertTrue(res.exact)
        self.assertEqual(res.n_seen_groups, 2)
        self.assertEqual(res.n_unseen_groups, 5)
        self.assertEqual(res.n_permutations, math.comb(7, 2))

    def test_leak_sampled_branch_against_dynamic_program(self) -> None:
        """Beyond ``max_exact`` the seeded p is within 4 MCSE of the exact one."""
        rng = random.Random(3)
        g, k = 40, 20
        values = [rng.randint(0, 30) for _ in range(g)]
        seen = [i < k for i in range(g)]
        s_obs = sum(values[:k])
        exact_p = dp_count_le(values, k, s_obs) / math.comb(g, k)
        res = leakage_permutation_test(
            [float(v) for v in values],
            list(range(g)),
            list(range(k)),
            n_permutations=20000,
            seed=5,
        )
        self.assertFalse(res.exact)
        self.assertEqual(res.n_permutations, 20000)
        mcse = math.sqrt(exact_p * (1 - exact_p) / 20000)
        self.assertLess(abs(res.p_value - exact_p), 4 * mcse + 1.0 / 20001)
        again = leakage_permutation_test(
            [float(v) for v in values],
            list(range(g)),
            list(range(k)),
            n_permutations=20000,
            seed=5,
        )
        self.assertEqual(again.p_value, res.p_value)
        self.assertTrue(seen[0])

    def test_leak_validation(self) -> None:
        """Inconsistent inputs are refused."""
        with self.assertRaises(ValueError):
            leakage_permutation_test([1.0, 2.0], ["a"], ["a"])
        with self.assertRaises(ValueError):
            leakage_permutation_test([], [], ["a"])
        with self.assertRaises(ValueError):
            leakage_permutation_test([1.0, 2.0], ["a", "b"], ["a", "b"])
        with self.assertRaises(ValueError):
            leakage_permutation_test([1.0, 2.0], ["a", "b"], ["z"])
        with self.assertRaises(ValueError):
            leakage_permutation_test([1.0, math.nan], ["a", "b"], ["a"])
        with self.assertRaises(ValueError):
            leakage_permutation_test([1.0, 2.0], ["a", "b"], ["a"], max_exact=0)
        out = leakage_permutation_test([1.0, 2.0], ["a", "b"], ["a"])
        self.assertIsInstance(out, LeakagePermutationResult)
        self.assertEqual(out.p_value, 0.5)


class LeakageSeededPowerTests(unittest.TestCase):
    """LEAK-POWER on records: a leaky and a clean design."""

    @staticmethod
    def _rejection_rate(shift: float, seed: int, reps: int) -> float:
        """Return the share of rejections at level 0.05.

        Args:
            shift: Mean reduction of the error of seen groups.
            seed: Seed.
            reps: Number of simulated studies.

        Returns:
            The rejection frequency.

        References:
            [EQ-MEAS-INT-064].

        """
        rng = random.Random(seed)
        g, k, per = 12, 6, 3
        groups = [i for i in range(g) for _ in range(per)]
        hits = 0
        for _ in range(reps):
            effect = [rng.gauss(0.0, 1.0) for _ in range(g)]
            errors = []
            for i in range(g):
                base = effect[i] - (shift if i < k else 0.0)
                errors.extend(base + rng.gauss(0.0, 0.5) for _ in range(per))
            res = leakage_permutation_test(errors, groups, list(range(k)))
            hits += res.p_value <= 0.05
        return hits / reps

    def test_leak_clean_design_size_is_exact(self) -> None:
        """Continuous errors: the size is ``floor(0.05 C) / C`` exactly."""
        c = math.comb(12, 6)
        exact = math.floor(0.05 * c) / c
        reps = 600
        rate = self._rejection_rate(0.0, 101, reps)
        mcse = math.sqrt(exact * (1 - exact) / reps)
        self.assertLess(abs(rate - exact), 4 * mcse)

    def test_leak_leaky_design_has_power(self) -> None:
        """A shift of 1.5 group standard deviations is detected often."""
        reps = 600
        power = self._rejection_rate(1.5, 102, reps)
        clean = self._rejection_rate(0.0, 101, reps)
        mcse = math.sqrt(power * (1 - power) / reps + clean * (1 - clean) / reps)
        self.assertGreater(power - clean, 5 * mcse)


if __name__ == "__main__":
    unittest.main()
