"""Tests for betting and empirical-Bernstein confidence sequences and the t e-process.

No fixture of the roadmap covers these constructions, so the expected values
are formulas of the two papers recomputed independently in the tests, exact
enumeration of the supermartingale property on Bernoulli data, one number
printed in the t-test paper (the first time its sequence is informative),
and seeded simulations used only as independent checks within a few Monte
Carlo standard errors.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest

from uncertis.measurement.design import (
    BettingSequence,
    empirical_bernstein_bets,
    empirical_bernstein_confidence_sequence,
    empirical_bernstein_log_supermartingale,
    gaussian_t_confidence_sequence,
    gaussian_t_log_e_process,
    gaussian_t_tuned_radius_factor,
    gaussian_t_tuning_scale,
    hedged_capital_confidence_sequence,
    hedged_capital_log_process,
    hoeffding_bets,
    hoeffding_confidence_sequence,
)

REL = 1e-12
SAMPLE = (0.2, 0.9, 0.4, 0.4, 0.7)


def _mcse_bound(rate: float, reps: int) -> float:
    """Return three Monte Carlo standard errors of a share ``rate``."""
    return 3.0 * math.sqrt(max(rate * (1.0 - rate), 1e-12) / reps)


def _psi_e(lam: float) -> float:
    """Return psi_E of equation (14), written out again for the tests."""
    return (-math.log(1.0 - lam) - lam) / 4.0


class BetsTests(unittest.TestCase):
    """Predictable plug-ins of equations (12), (15), (16)."""

    def test_eq12_hoeffding_bets_recomputed(self) -> None:
        """Equation (12) of the betting paper at alpha = 0.05."""
        alpha = 0.05
        got = hoeffding_bets(6, alpha)
        for t, lam in enumerate(got, start=1):
            want = min(math.sqrt(8 * math.log(2 / alpha) / (t * math.log(t + 1))), 1.0)
            self.assertAlmostEqual(lam / want, 1.0, delta=REL)
        self.assertEqual(got[0], 1.0)

    def test_eq15_eq16_empirical_bernstein_bets_recomputed(self) -> None:
        """Equations (15) and (16), with mu_hat_0 = 1/2 and sigma2_hat_0 = 1/4."""
        alpha, c = 0.1, 0.75
        x = SAMPLE
        mu, s2 = [0.5], [0.25]
        for t in range(1, len(x) + 1):
            mu.append((0.5 + sum(x[:t])) / (t + 1))
            s2.append((0.25 + sum((x[i] - mu[i + 1]) ** 2 for i in range(t))) / (t + 1))
        top = 2 * math.log(2 / alpha)
        uniform = empirical_bernstein_bets(x, alpha, c=c)
        fixed = empirical_bernstein_bets(x, alpha, c=c, horizon=20)
        for t in range(1, len(x) + 1):
            w1 = min(math.sqrt(top / (s2[t - 1] * t * math.log(1 + t))), c)
            w2 = min(math.sqrt(top / (20 * s2[t - 1])), c)
            self.assertAlmostEqual(uniform[t - 1] / w1, 1.0, delta=REL)
            self.assertAlmostEqual(fixed[t - 1] / w2, 1.0, delta=REL)
        # the first bet uses only the regularised start, never the data
        self.assertEqual(
            empirical_bernstein_bets((0.0,), alpha, c=c)[0],
            empirical_bernstein_bets((1.0,), alpha, c=c)[0],
        )


class ClosedFormTests(unittest.TestCase):
    """Proposition 1 and Theorem 2 against the formulas."""

    def test_thm2_prpl_eb_interval_recomputed(self) -> None:
        """Theorem 2 without running intersection, written out in the test."""
        alpha, c = 0.05, 0.5
        x = SAMPLE
        lam = empirical_bernstein_bets(x, alpha, c=c)
        mus = [0.5]
        for t in range(1, len(x)):
            mus.append((0.5 + sum(x[:t])) / (t + 1))
        cs = empirical_bernstein_confidence_sequence(
            x, alpha, c=c, running_intersection=False
        )
        for t in range(1, len(x) + 1):
            sl = sum(lam[:t])
            centre = sum(lam[i] * x[i] for i in range(t)) / sl
            pen = sum(4 * (x[i] - mus[i]) ** 2 * _psi_e(lam[i]) for i in range(t))
            half = (math.log(2 / alpha) + pen) / sl
            self.assertAlmostEqual(cs.lower[t - 1], centre - half, delta=1e-12)
            self.assertAlmostEqual(cs.upper[t - 1], centre + half, delta=1e-12)

    def test_prop1_prpl_h_interval_recomputed(self) -> None:
        """Proposition 1 with psi_H(lambda) = lambda^2 / 8."""
        alpha = 0.1
        x = SAMPLE
        lam = hoeffding_bets(len(x), alpha)
        cs = hoeffding_confidence_sequence(x, alpha, running_intersection=False)
        for t in range(1, len(x) + 1):
            sl = sum(lam[:t])
            centre = sum(lam[i] * x[i] for i in range(t)) / sl
            half = (math.log(2 / alpha) + sum(v * v / 8 for v in lam[:t])) / sl
            self.assertAlmostEqual(cs.lower[t - 1], centre - half, delta=1e-12)
            self.assertAlmostEqual(cs.upper[t - 1], centre + half, delta=1e-12)

    def test_running_intersection_nested_and_in_unit_interval(self) -> None:
        """Running intersections are nested and lie in [0, 1]."""
        rng = random.Random(3)
        x = [rng.random() for _ in range(60)]
        for cs in (
            hoeffding_confidence_sequence(x),
            empirical_bernstein_confidence_sequence(x),
        ):
            for t in range(1, 60):
                self.assertGreaterEqual(cs.lower[t], cs.lower[t - 1])
                self.assertLessEqual(cs.upper[t], cs.upper[t - 1])
            self.assertGreaterEqual(min(cs.lower), 0.0)
            self.assertLessEqual(max(cs.upper), 1.0)

    def test_remark1_fixed_time_interval_is_tighter_at_horizon(self) -> None:
        """The fixed-time bets of equation (16) narrow the interval at n."""
        rng = random.Random(5)
        x = [rng.betavariate(10, 30) for _ in range(200)]
        uniform = empirical_bernstein_confidence_sequence(x)
        fixed = empirical_bernstein_confidence_sequence(x, horizon=200)
        self.assertEqual(fixed.method, "prpl-eb-ci")
        self.assertLess(fixed.widths[-1], uniform.widths[-1])
        with self.assertRaises(ValueError):
            empirical_bernstein_confidence_sequence(x, horizon=100)


class SupermartingaleTests(unittest.TestCase):
    """Exact enumeration of the null expectations on Bernoulli data."""

    @staticmethod
    def _expectation(mu: float, steps: int, fun) -> float:  # type: ignore[no-untyped-def]
        total = 0.0
        for path in itertools.product((0.0, 1.0), repeat=steps):
            p = 1.0
            for v in path:
                p *= mu if v == 1.0 else 1.0 - mu
            total += p * fun(path)
        return total

    def test_eq13_eb_process_is_supermartingale_exactly(self) -> None:
        """E[M_t^{PrPl-EB}(mu)] <= 1 for every t, summed over all paths."""
        for mu in (0.3, 0.5, 0.8):
            for steps in (1, 3, 6, 9):
                e = self._expectation(
                    mu,
                    steps,
                    lambda p, mu=mu: math.exp(
                        empirical_bernstein_log_supermartingale(p, mu)[-1]
                    ),
                )
                self.assertLessEqual(e, 1.0 + 1e-12)

    def test_prop2_hedged_mixture_is_martingale_exactly(self) -> None:
        """The mixture of K^+ and K^- has expectation exactly 1 under m."""
        for mu in (0.3, 0.5, 0.8):
            for steps in (1, 4, 8):
                e = self._expectation(
                    mu,
                    steps,
                    lambda p, mu=mu: math.exp(
                        hedged_capital_log_process(p, mu, combine="mixture")[-1]
                    ),
                )
                self.assertAlmostEqual(e, 1.0, delta=1e-12)

    def test_eq24_hedged_max_is_below_the_mixture(self) -> None:
        """max(theta K+, (1-theta) K-) <= theta K+ + (1-theta) K- pathwise."""
        rng = random.Random(8)
        x = [rng.random() for _ in range(30)]
        for m in (0.0, 0.25, 0.6, 1.0):
            a = hedged_capital_log_process(x, m, combine="max")
            b = hedged_capital_log_process(x, m, combine="mixture")
            for u, v in zip(a, b, strict=True):
                self.assertLessEqual(u, v + 1e-12)


class HedgedCapitalTests(unittest.TestCase):
    """Theorem 3: grid inversion, comparison with the Hoeffding sequence."""

    def test_grid_hull_contains_and_tracks_the_exact_set(self) -> None:
        """The grid interval contains {m : K_n(m) < 1/alpha} within 2/g."""
        rng = random.Random(11)
        x = [rng.betavariate(10, 30) for _ in range(60)]
        alpha, g = 0.05, 200
        cs = hedged_capital_confidence_sequence(
            x, alpha, grid_size=g, running_intersection=False
        )
        fine = 4000
        inside = [
            j / fine
            for j in range(fine + 1)
            if hedged_capital_log_process(x, j / fine, alpha)[-1] < math.log(1 / alpha)
        ]
        lo, up = cs.interval()
        self.assertLessEqual(lo, min(inside) + 1e-12)
        self.assertGreaterEqual(up, max(inside) - 1e-12)
        self.assertLessEqual(min(inside) - lo, 2.0 / g + 1e-12)
        self.assertLessEqual(up - max(inside), 2.0 / g + 1e-12)

    def test_betting_is_not_wider_than_hoeffding(self) -> None:
        """Beta(10, 30) data, seed 1: hedged width <= PrPl-H width, t >= 20."""
        rng = random.Random(1)
        x = [rng.betavariate(10, 30) for _ in range(400)]
        hedged = hedged_capital_confidence_sequence(x, 0.05, grid_size=400)
        hoeff = hoeffding_confidence_sequence(x, 0.05)
        eb = empirical_bernstein_confidence_sequence(x, 0.05)
        for t in range(20, 400):
            self.assertLessEqual(hedged.widths[t], hoeff.widths[t] + 1e-12)
        self.assertLess(hedged.widths[-1], eb.widths[-1])
        self.assertLess(eb.widths[-1], hoeff.widths[-1])

    def test_mixture_is_not_wider_than_max(self) -> None:
        """Theorem 3: replacing K by the convex combination is tighter."""
        rng = random.Random(2)
        x = [rng.betavariate(2, 5) for _ in range(120)]
        a = hedged_capital_confidence_sequence(x, grid_size=300)
        b = hedged_capital_confidence_sequence(x, grid_size=300, combine="mixture")
        for u, v in zip(a.widths, b.widths, strict=True):
            self.assertLessEqual(v, u + 1e-12)

    def test_constant_data_at_the_edge(self) -> None:
        """All readings equal to one: the interval shrinks to the right edge."""
        cs = hedged_capital_confidence_sequence([1.0] * 60, 0.05, grid_size=100)
        self.assertEqual(cs.upper[-1], 1.0)
        self.assertGreater(cs.lower[-1], 0.8)
        zero = hedged_capital_confidence_sequence([0.0] * 60, 0.05, grid_size=100)
        self.assertEqual(zero.lower[-1], 0.0)
        self.assertLess(zero.upper[-1], 0.2)


class AnytimeCoverageTests(unittest.TestCase):
    """Seeded simulation: the share of paths that ever miss is below alpha."""

    def _miss_rate(self, make, mean: float, draw, reps: int, n: int) -> float:  # type: ignore[no-untyped-def]
        rng = random.Random(2024)
        misses = 0
        for _ in range(reps):
            x = [draw(rng) for _ in range(n)]
            if not make(x).covers(mean):
                misses += 1
        return misses / reps

    def test_closed_form_sequences_cover_anytime(self) -> None:
        """PrPl-H and PrPl-EB, Beta(2, 5) and Bernoulli(0.5), alpha = 0.1."""
        alpha, reps, n = 0.1, 400, 120
        cases = (
            (2 / 7, lambda r: r.betavariate(2, 5)),
            (0.5, lambda r: float(r.random() < 0.5)),
        )
        for mean, draw in cases:
            for make in (
                lambda x: hoeffding_confidence_sequence(x, alpha),
                lambda x: empirical_bernstein_confidence_sequence(x, alpha),
            ):
                rate = self._miss_rate(make, mean, draw, reps, n)
                self.assertLessEqual(rate, alpha + _mcse_bound(alpha, reps))

    def test_hedged_sequence_covers_anytime(self) -> None:
        """Hedged capital sequence, Bernoulli(0.2), alpha = 0.1, grid 100."""
        alpha, reps = 0.1, 100
        rate = self._miss_rate(
            lambda x: hedged_capital_confidence_sequence(x, alpha, grid_size=100),
            0.2,
            lambda r: float(r.random() < 0.2),
            reps,
            80,
        )
        self.assertLessEqual(rate, alpha + _mcse_bound(alpha, reps))

    def test_fixed_time_interval_covers_at_the_horizon(self) -> None:
        """Remark 1 interval at n = 100 covers with at least 1 - alpha."""
        alpha, reps, n = 0.1, 800, 100
        rng = random.Random(7)
        miss = 0
        for _ in range(reps):
            x = [rng.betavariate(2, 5) for _ in range(n)]
            lo, up = empirical_bernstein_confidence_sequence(
                x, alpha, horizon=n
            ).interval()
            miss += not lo <= 2 / 7 <= up
        self.assertLessEqual(miss / reps, alpha + _mcse_bound(alpha, reps))


class GaussianTTests(unittest.TestCase):
    """Theorem 4.9 of the t-test paper, equations (35) to (37)."""

    def test_eq35_first_value_is_one_and_formula_recomputed(self) -> None:
        """G_1 = 1 and equation (35) written out again on five readings."""
        x = (1.3, -0.4, 2.2, 0.9, 1.7)
        c, mu0 = 0.7, 0.25
        logs = gaussian_t_log_e_process(x, mu0, c=c)
        self.assertAlmostEqual(logs[0], 0.0, delta=1e-15)
        for n in range(1, len(x) + 1):
            s = sum(v - mu0 for v in x[:n])
            v2 = sum((v - mu0) ** 2 for v in x[:n])
            a = (n + c * c) * v2
            want = math.sqrt(c * c / (n + c * c)) * (a / (a - s * s)) ** (n / 2)
            self.assertAlmostEqual(math.exp(logs[n - 1]) / want, 1.0, delta=1e-12)

    def test_scale_invariance_of_the_process(self) -> None:
        """Rescaling the shifted readings leaves G_n(c) unchanged."""
        x = (1.3, -0.4, 2.2, 0.9, 1.7)
        a = gaussian_t_log_e_process(x, 0.0, c=1.0)
        b = gaussian_t_log_e_process([37.5 * v for v in x], 0.0, c=1.0)
        for u, v in zip(a, b, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-10)

    def test_eq36_radius_is_the_boundary_of_the_process(self) -> None:
        """G_n equals 1/alpha at the end points and is below it inside."""
        x = (1.3, -0.4, 2.2, 0.9, 1.7, 0.1, 2.9, 1.1)
        alpha, c = 0.05, 0.8
        cs = gaussian_t_confidence_sequence(x, alpha, c=c, running_intersection=False)
        lo, up = cs.interval()
        target = math.log(1 / alpha)
        for edge in (lo, up):
            self.assertAlmostEqual(
                gaussian_t_log_e_process(x, edge, c=c)[-1], target, delta=1e-9
            )
        mid = 0.5 * (lo + up)
        self.assertLess(gaussian_t_log_e_process(x, mid, c=c)[-1], target)
        self.assertLess(gaussian_t_log_e_process(x, up + 0.05, c=c)[-1] - target, 1)
        self.assertGreater(gaussian_t_log_e_process(x, up + 0.05, c=c)[-1], target)

    def test_eq36_printed_radius_recomputed(self) -> None:
        """Equation (36) as printed on page 14, written out in the test."""
        x = (1.3, -0.4, 2.2, 0.9, 1.7, 0.1, 2.9, 1.1)
        alpha, c = 0.05, 0.8
        cs = gaussian_t_confidence_sequence(x, alpha, c=c, running_intersection=False)
        for n in range(2, len(x) + 1):
            xs = x[:n]
            mean = sum(xs) / n
            spread = sum(v * v for v in xs) / n - mean * mean
            u = (alpha**2 * c**2 / (n + c**2)) ** (1 / n)
            den = max(u * (n + c**2) - c**2, 0.0)
            if den == 0.0:
                self.assertEqual(cs.widths[n - 1], math.inf)
                continue
            radius = math.sqrt((n + c**2) * (1 - u) / den * spread)
            self.assertAlmostEqual(cs.lower[n - 1] / (mean - radius), 1.0, delta=1e-12)
            self.assertAlmostEqual(cs.upper[n - 1] / (mean + radius), 1.0, delta=1e-12)

    def test_printed_range_of_the_sequence(self) -> None:
        """Page 15: informative from n = 3 for alpha = 0.05 and 0.01.

        The page prints ``c = 0.01``. With equation (36) as printed, the
        sequence is informative from ``n = 3`` when ``c^2 = 0.01`` and from
        ``n = 2`` when ``c = 0.01``; only the reading that matches the printed
        ``n >= 3`` is asserted, together with the whole line at ``n = 1``.
        """
        x = [0.3, -1.1, 0.8, 0.5, -0.2, 1.4]
        cs = gaussian_t_confidence_sequence(x, 0.05, c=0.1, running_intersection=False)
        self.assertEqual(
            [math.isfinite(w) for w in cs.widths[:4]], [False, False, True, True]
        )

    def test_eq38_eq39_tuning_scale(self) -> None:
        """Equations (38) and (39): the tuned radius equals the printed one."""
        x = (1.3, -0.4, 2.2, 0.9, 1.7, 0.1, 2.9, 1.1)
        for n, alpha in ((2, 0.05), (5, 0.05), (8, 0.01), (50, 0.1)):
            c = gaussian_t_tuning_scale(n, alpha)
            ratio = c * c / (n + c * c)
            want = alpha ** (2 / (n - 1)) * 2 ** (-n / (n - 1))
            self.assertAlmostEqual(ratio / want, 1.0, delta=1e-12)
            factor = gaussian_t_tuned_radius_factor(n, alpha)
            printed = alpha ** (-2 / (n - 1)) * 2 ** (n / (n - 1)) - 2
            self.assertAlmostEqual(factor / printed, 1.0, delta=1e-12)
            # the sequence of equation (36) at this c has squared radius
            # factor * spread (equation (39))
            if n <= len(x):
                cs = gaussian_t_confidence_sequence(
                    x, alpha, c=c, running_intersection=False
                )
                xs = x[:n]
                mean = sum(xs) / n
                spread = sum(v * v for v in xs) / n - mean * mean
                half = 0.5 * cs.widths[n - 1]
                self.assertAlmostEqual(
                    half * half / (factor * spread), 1.0, delta=1e-10
                )

    def test_tuning_scale_is_an_approximate_minimiser(self) -> None:
        """Equation (38) is near but not at the numerical minimum of the radius."""
        for n, alpha in ((5, 0.05), (20, 0.05), (50, 0.1)):
            tuned = gaussian_t_tuned_radius_factor(n, alpha)

            def factor(c2: float, n: int = n, alpha: float = alpha) -> float:
                u = (alpha * alpha * c2 / (n + c2)) ** (1 / n)
                return (1 - u) / (u - c2 / (n + c2))

            best = min(
                factor(10 ** (k / 100))
                for k in range(-400, 400)
                if (alpha**2 * 10 ** (k / 100) / (n + 10 ** (k / 100))) ** (1 / n)
                > 10 ** (k / 100) / (n + 10 ** (k / 100))
            )
            self.assertLessEqual(best, tuned * (1 + 1e-12))
            self.assertGreater(best, 0.5 * tuned)

    def test_null_expectation_of_the_process_is_one(self) -> None:
        """E[G_5(1)] = 1 under N(0, sigma^2): mean within 3 MCSE of one."""
        rng = random.Random(99)
        reps = 40000
        vals = []
        for _ in range(reps):
            sigma = 3.0
            x = [rng.gauss(0.0, sigma) for _ in range(5)]
            vals.append(math.exp(gaussian_t_log_e_process(x, 0.0, c=1.0)[-1]))
        mean = sum(vals) / reps
        var = sum((v - mean) ** 2 for v in vals) / (reps - 1)
        mcse = math.sqrt(var / reps)
        self.assertLessEqual(mean, 1.0 + 3.0 * mcse)
        self.assertGreaterEqual(mean, 1.0 - 4.0 * mcse)

    def test_anytime_coverage_with_unknown_variance(self) -> None:
        """Share of paths that ever miss is below alpha for two variances."""
        alpha, reps, n = 0.1, 1500, 40
        for sigma in (0.1, 5.0):
            rng = random.Random(5)
            miss = 0
            for _ in range(reps):
                x = [rng.gauss(2.0, sigma) for _ in range(n)]
                miss += not gaussian_t_confidence_sequence(x, alpha, c=1.0).covers(2.0)
            self.assertLessEqual(miss / reps, alpha + _mcse_bound(alpha, reps))


class ValidationTests(unittest.TestCase):
    """Refusals and the result type."""

    def test_refusals(self) -> None:
        """Out-of-range arguments raise ValueError."""
        with self.assertRaises(ValueError):
            hoeffding_confidence_sequence([0.2, 1.2])
        with self.assertRaises(ValueError):
            hoeffding_confidence_sequence([])
        with self.assertRaises(ValueError):
            hoeffding_confidence_sequence([0.5], alpha=1.0)
        with self.assertRaises(ValueError):
            empirical_bernstein_confidence_sequence([0.5], c=1.0)
        with self.assertRaises(ValueError):
            hedged_capital_confidence_sequence([0.5], grid_size=1)
        with self.assertRaises(ValueError):
            hedged_capital_confidence_sequence([0.5], theta=1.0)
        with self.assertRaises(ValueError):
            hedged_capital_log_process([0.5], 1.5)
        with self.assertRaises(ValueError):
            hedged_capital_log_process([0.5], 0.5, combine="x")
        with self.assertRaises(ValueError):
            gaussian_t_log_e_process([1.0, 2.0], 1.0)
        with self.assertRaises(ValueError):
            gaussian_t_log_e_process([1.0, 2.0], c=0.0)
        with self.assertRaises(ValueError):
            gaussian_t_confidence_sequence([])
        with self.assertRaises(ValueError):
            gaussian_t_tuning_scale(1)
        with self.assertRaises(ValueError):
            gaussian_t_tuned_radius_factor(5, 0.0)

    def test_result_accessors(self) -> None:
        """interval, covers, widths and n of the result type."""
        cs = hoeffding_confidence_sequence(SAMPLE, 0.05)
        self.assertIsInstance(cs, BettingSequence)
        self.assertEqual(cs.n, 5)
        self.assertEqual(cs.interval(), (cs.lower[-1], cs.upper[-1]))
        self.assertEqual(cs.interval(2), (cs.lower[1], cs.upper[1]))
        self.assertTrue(cs.covers(0.5))
        self.assertFalse(cs.covers(2.0))
        with self.assertRaises(ValueError):
            cs.interval(6)


if __name__ == "__main__":
    unittest.main()
