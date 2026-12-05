"""Tests for the other bets of Appendix B of Waudby-Smith and Ramdas.

No fixture of the roadmap covers these bets, so every expected number is a
formula printed in Appendix B (pages 40 to 44 of arXiv:2010.09686v7)
recomputed independently in the tests (exact rational arithmetic for the LBOW
bet, a straight transcription of Algorithm 1 and of Algorithm 2, a direct
product for the grid mixtures), exact enumeration of all draw sequences of a
four-point law and of all orders of small finite populations (the martingale
property, the coverage), brute-force maximisation of the LBOW lower bound,
and one seeded simulation used only as an independent check within Monte
Carlo standard errors.
"""

from __future__ import annotations

import itertools
import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement.design import (
    BetSpec,
    appendix_b_bets,
    appendix_b_confidence_sequence,
    appendix_b_log_capital,
    conbo_confidence_sequence,
    conbo_log_capital,
    dkelly_log_capital,
    gkelly_log_capital,
    hgkelly_log_capital,
    lbow_bet,
    lbow_hindsight_bet,
    lbow_log_lower_bound,
)

REL = 1e-12
ETA = 2.0 / (2.0 - math.log(3.0))
SUPPORT = (0.0, 0.25, 0.6, 1.0)
PROBS = (0.3, 0.2, 0.4, 0.1)
MEAN = math.fsum(p * v for p, v in zip(PROBS, SUPPORT, strict=True))
POP5 = (0.0, 0.15, 0.4, 0.7, 1.0)
POP6 = (0.05, 0.2, 0.35, 0.6, 0.85, 1.0)


def _close(a: float, b: float, rel: float = REL) -> bool:
    """Return whether ``a`` and ``b`` agree to a relative tolerance."""
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-300)


def _sequences(n: int) -> list[tuple[tuple[float, ...], float]]:
    """Return every draw sequence of the four-point law with its probability."""
    out = []
    for idx in itertools.product(range(len(SUPPORT)), repeat=n):
        prob = math.prod(PROBS[i] for i in idx)
        out.append((tuple(SUPPORT[i] for i in idx), prob))
    return out


def _spec_list() -> list[tuple[str, BetSpec]]:
    """Return the single-strategy specifications under test."""
    return [
        ("lbow", BetSpec("lbow")),
        ("lbow-raw", BetSpec("lbow", regularised=False)),
        ("ons-printed", BetSpec("ons")),
        ("ons-ascent", BetSpec("ons", convention="ascent")),
        ("agrapa", BetSpec("agrapa")),
    ]


class LbowTests(unittest.TestCase):
    """LBOW: Lemma 3, equations (45) to (47) and the hindsight bet."""

    def test_lemma3_inequalities_on_a_grid(self) -> None:
        """Lemma 3 (page 41) holds on a grid of ``y``, ``lambda`` and ``m``."""
        for m in (0.1, 0.35, 0.5, 0.8, 0.95):
            for k in range(0, 40):
                lam = (k / 40.0) / m
                for y in (-m, -0.5 * m, 0.0, 0.3 * (1 - m), 1 - m):
                    left = math.log(1 + lam * y)
                    right = lam * y + y * y / m**2 * (math.log(1 - m * lam) + m * lam)
                    self.assertGreaterEqual(left, right - 1e-13)
            for k in range(0, 40):
                lam = -(k / 40.0) / (1 - m)
                w = 1 - m
                for y in (-m, -0.5 * m, 0.0, 0.3 * w, w):
                    left = math.log(1 + lam * y)
                    right = lam * y + y * y / w**2 * (math.log(1 + w * lam) - w * lam)
                    self.assertGreaterEqual(left, right - 1e-13)

    def test_hindsight_bet_is_the_stationary_point_and_the_maximiser(self) -> None:
        """The printed hindsight bet zeroes the derivative of (45)/(46)."""
        rng = random.Random(5)
        for _ in range(30):
            m = rng.uniform(0.15, 0.85)
            x = [rng.random() for _ in range(rng.randint(3, 25))]
            lam = lbow_hindsight_bet(x, m)
            s = sum(v - m for v in x)
            q = sum((v - m) ** 2 for v in x)
            if s >= 0:
                score = s - q * lam / (1 - m * lam)
            else:
                w = 1 - m
                score = s - q * lam / (1 + w * lam)
            self.assertAlmostEqual(score, 0.0, delta=1e-10 * (abs(s) + q))
            best = lbow_log_lower_bound(lam, x, m)
            lo, hi = -1 / (1 - m), 1 / m
            for k in range(1, 400):
                other = lo + (hi - lo) * k / 400
                self.assertGreaterEqual(best, lbow_log_lower_bound(other, x, m) - 1e-9)

    def test_lower_bound_is_below_the_log_capital(self) -> None:
        """Equations (45) and (46) bound ``log prod (1 + lambda (X - m))``."""
        rng = random.Random(6)
        for _ in range(40):
            m = rng.uniform(0.1, 0.9)
            x = [rng.random() for _ in range(rng.randint(1, 20))]
            lam = rng.uniform(-0.99 / (1 - m), 0.99 / m)
            exact = sum(math.log1p(lam * (v - m)) for v in x)
            self.assertLessEqual(lbow_log_lower_bound(lam, x, m), exact + 1e-12)

    def test_bet_against_exact_rational_arithmetic(self) -> None:
        """Equation (47) with empirical moments, by exact fractions."""
        prev = (Fraction(1, 5), Fraction(4, 5), Fraction(9, 10), Fraction(1, 2))
        m = Fraction(1, 2)
        mu = sum(prev) / 4
        var = sum((v - mu) ** 2 for v in prev) / 4
        gap = mu - m
        omega = m if gap >= 0 else 1 - m
        expected = gap / (omega * abs(gap) + var + gap * gap)
        got = lbow_bet([float(v) for v in prev], 0.5, 0.999999, regularised=False)
        self.assertLess(float(expected), 0.999999 / 0.5)
        self.assertTrue(_close(got, float(expected)))
        # the same with the negative side (omega = 1 - m)
        prev2 = tuple(1 - v for v in prev)
        mu2 = sum(prev2) / 4
        var2 = sum((v - mu2) ** 2 for v in prev2) / 4
        gap2 = mu2 - m
        self.assertLess(gap2, 0)
        expected2 = gap2 / ((1 - m) * abs(gap2) + var2 + gap2 * gap2)
        got2 = lbow_bet([float(v) for v in prev2], 0.5, 0.999999, regularised=False)
        self.assertTrue(_close(got2, float(expected2)))

    def test_unregularised_bet_is_the_hindsight_bet_of_the_previous_draws(
        self,
    ) -> None:
        """The empirical-moment LBOW bet equals the hindsight bet (derived)."""
        rng = random.Random(7)
        for _ in range(40):
            m = rng.uniform(0.2, 0.8)
            x = [rng.random() for _ in range(rng.randint(2, 15))]
            hind = lbow_hindsight_bet(x, m)
            bet = lbow_bet(x, m, 0.999999, regularised=False)
            lo, hi = -0.999999 / (1 - m), 0.999999 / m
            if lo < hind < hi:
                self.assertTrue(_close(bet, hind))
            else:
                self.assertTrue(lo - 1e-12 <= bet <= hi + 1e-12)

    def test_lbow_is_the_agrapa_bet_shrunk_by_omega(self) -> None:
        """LBOW equals aGRAPA over ``1 + omega |g| / (sigma2 + g^2)`` (derived)."""
        rng = random.Random(8)
        for _ in range(40):
            m = rng.uniform(0.2, 0.8)
            x = [rng.random() for _ in range(rng.randint(2, 15))]
            mu = sum(x) / len(x)
            var = sum((v - mu) ** 2 for v in x) / len(x)
            gap = mu - m
            omega = m if gap >= 0 else 1 - m
            agr = gap / (var + gap * gap)
            shrunk = agr / (1 + omega * abs(gap) / (var + gap * gap))
            bet = lbow_bet(x, m, 0.999999, regularised=False)
            if abs(shrunk) < 0.999999 * min(1 / m, 1 / (1 - m)):
                self.assertTrue(_close(bet, shrunk))
            self.assertLessEqual(abs(bet), abs(agr) + 1e-12)

    def test_bets_stay_in_the_truncated_range(self) -> None:
        """Every LBOW bet lies in ``[-c/(1 - m), c/m]``."""
        rng = random.Random(9)
        for _ in range(60):
            m = rng.uniform(0.02, 0.98)
            c = rng.choice((0.5, 0.75, 0.9))
            x = [rng.betavariate(2, 5) ** rng.choice((1, 0.3)) for _ in range(12)]
            for reg in (True, False):
                for t in range(len(x) + 1):
                    bet = lbow_bet(x[:t], m, c, regularised=reg)
                    self.assertTrue(-c / (1 - m) - 1e-12 <= bet <= c / m + 1e-12)

    def test_validation(self) -> None:
        """Arguments out of range are refused."""
        with self.assertRaises(ValueError):
            lbow_bet([0.5], 0.0)
        with self.assertRaises(ValueError):
            lbow_bet([1.5], 0.5)
        with self.assertRaises(ValueError):
            lbow_bet([0.5], 0.5, 1.0)
        with self.assertRaises(ValueError):
            lbow_log_lower_bound(2.5, [0.5], 0.5)
        with self.assertRaises(ValueError):
            BetSpec("kelly")
        with self.assertRaises(ValueError):
            BetSpec("ons", convention="descent")
        with self.assertRaises(ValueError):
            BetSpec("ons", initial_bet=1.5)


def _ons_transcription(
    x: list[float], m: float, c: float, printed: bool
) -> list[float]:
    """Return the bets of Algorithm 1 written step by step (test oracle)."""
    lam = [1.0]
    a = 1.0
    for t in range(len(x) - 1):
        y = x[t] - m
        z = y / (1 - y * lam[t]) if printed else y / (1 + y * lam[t])
        a = a + z * z
        step = 2 / (2 - math.log(3)) * z / a
        new = lam[t] - step if printed else lam[t] + step
        lam.append(max(-c / (1 - m), min(new, c / m)))
    return lam


class OnsTests(unittest.TestCase):
    """ONS-m: Algorithm 1 as printed and the ascent form."""

    def test_first_step_by_hand(self) -> None:
        """One step of Algorithm 1 with ``X_1 = 0.9``, ``m = 0.5``, ``c = 0.75``."""
        y = 0.4
        z = y / (1 - y * 1.0)
        a = 1 + z * z
        expected = max(-1.5, min(1.0 - ETA * z / a, 1.5))
        got = appendix_b_bets([0.9, 0.3], 0.5, BetSpec("ons"))
        self.assertEqual(got[0], 1.0)
        self.assertTrue(_close(got[1], expected))
        self.assertTrue(_close(expected, 1.0 - ETA * (2 / 3) / (1 + 4 / 9)))

    def test_matches_a_transcription_of_the_algorithm(self) -> None:
        """Both conventions agree with a step-by-step transcription (1e-12)."""
        rng = random.Random(10)
        for _ in range(40):
            m = rng.uniform(0.05, 0.95)
            c = rng.choice((0.5, 0.75))
            x = [rng.random() for _ in range(rng.randint(2, 40))]
            for printed in (True, False):
                spec = BetSpec(
                    "ons", c=c, convention="printed" if printed else "ascent"
                )
                got = appendix_b_bets(x, m, spec)
                want = _ons_transcription(x, m, c, printed)
                for a, b in zip(got, want, strict=True):
                    self.assertTrue(_close(a, b) or abs(a - b) < 1e-14)

    def test_bets_stay_in_range(self) -> None:
        """``lambda_1 = 1`` is inside ``(-1/(1 - m), 1/m)``; later bets are clipped."""
        rng = random.Random(11)
        for _ in range(50):
            m = rng.uniform(0.02, 0.98)
            c = 0.75
            x = [rng.random() for _ in range(30)]
            for conv in ("printed", "ascent"):
                bets = appendix_b_bets(x, m, BetSpec("ons", c=c, convention=conv))
                self.assertTrue(-1 / (1 - m) < bets[0] < 1 / m)
                for bet in bets[1:]:
                    self.assertTrue(-c / (1 - m) - 1e-12 <= bet <= c / m + 1e-12)

    def test_printed_update_moves_the_bet_against_the_data(self) -> None:
        """With every draw at 0.8 and ``m = 0.5`` the printed bets fall to ``-c/(1-m)``.

        Characterisation of the printed sign (see the module notes): the
        ascent form rises to ``c/m`` and earns capital, the printed form loses.
        """
        x = [0.8] * 25
        printed = appendix_b_bets(x, 0.5, BetSpec("ons"))
        ascent = appendix_b_bets(x, 0.5, BetSpec("ons", convention="ascent"))
        self.assertTrue(_close(printed[-1], -1.5))
        self.assertTrue(_close(ascent[-1], 1.5))
        lp = appendix_b_log_capital(x, 0.5, BetSpec("ons"))
        la = appendix_b_log_capital(x, 0.5, BetSpec("ons", convention="ascent"))
        self.assertLess(lp[-1], 0.0)
        self.assertGreater(la[-1], 5.0)

    def test_pinned_and_impossible_candidates(self) -> None:
        """Candidates 0 and 1 are pinned or impossible, never a crash."""
        spec = BetSpec("ons")
        self.assertEqual(appendix_b_log_capital([0.0, 0.0], 0.0, spec), (0.0, 0.0))
        self.assertEqual(appendix_b_log_capital([0.0, 0.5], 0.0, spec), (0.0, math.inf))
        self.assertEqual(appendix_b_log_capital([1.0, 1.0], 1.0, spec), (0.0, 0.0))


class MartingaleTests(unittest.TestCase):
    """Every capital process is a nonnegative martingale under the null."""

    def _expectations(self, n: int, log_path) -> list[float]:  # type: ignore[no-untyped-def]
        """Return ``E[K_t]`` for ``t = 1..n`` by enumerating all sequences."""
        acc = [0.0] * n
        for seq, prob in _sequences(n):
            path = log_path(seq)
            for t in range(n):
                acc[t] += prob * math.exp(path[t])
        return acc

    def test_single_bets_have_expectation_one(self) -> None:
        """``E[K_t(mu)] = 1`` by exact enumeration of all 4^5 sequences."""
        for name, spec in _spec_list():
            exp = self._expectations(
                5, lambda s, spec=spec: appendix_b_log_capital(s, MEAN, spec)
            )
            for t, val in enumerate(exp, start=1):
                self.assertAlmostEqual(val, 1.0, delta=1e-12, msg=f"{name} t={t}")

    def test_mixtures_have_expectation_one(self) -> None:
        """dKelly, gKelly and hgKelly (``theta = 0.3``) have ``E[K_t] = 1``."""
        specs = [
            BetSpec("lbow"),
            BetSpec("ons", convention="ascent"),
            BetSpec("agrapa"),
        ]
        cases = {
            "dkelly": lambda s: dkelly_log_capital(s, MEAN, specs),
            "gkelly": lambda s: gkelly_log_capital(s, MEAN, 7),
            "hgkelly": lambda s: hgkelly_log_capital(s, MEAN, 6, 0.3),
        }
        for name, fn in cases.items():
            exp = self._expectations(5, fn)
            for t, val in enumerate(exp, start=1):
                self.assertAlmostEqual(val, 1.0, delta=1e-12, msg=f"{name} t={t}")

    def test_conbo_products_have_expectation_one(self) -> None:
        """The ConBo products are martingales; their maximum is a supermartingale."""
        for spec in (BetSpec("lbow"), BetSpec("ons", convention="ascent")):
            n = 4
            plus = [0.0] * n
            minus = [0.0] * n
            mix = [0.0] * n
            top = [0.0] * n
            for seq, prob in _sequences(n):
                run = conbo_log_capital(
                    seq, 0.1, spec, candidates=[MEAN], theta=0.4, grid_size=20
                )
                for t in range(n):
                    kp = math.exp(run.log_plus[0][t])
                    km = math.exp(run.log_minus[0][t])
                    plus[t] += prob * kp
                    minus[t] += prob * km
                    mix[t] += prob * (0.4 * kp + 0.6 * km)
                    top[t] += prob * math.exp(run.log_capital[0][t])
            for t in range(n):
                self.assertAlmostEqual(plus[t], 1.0, delta=1e-12)
                self.assertAlmostEqual(minus[t], 1.0, delta=1e-12)
                self.assertAlmostEqual(mix[t], 1.0, delta=1e-12)
                self.assertLessEqual(top[t], 1.0 + 1e-12)

    def test_without_replacement_all_orders(self) -> None:
        """``E[K_t^WoR(mu)] = 1`` over all 120 orders of a five-point population."""
        mu = math.fsum(POP5) / 5
        specs = [BetSpec("lbow"), BetSpec("ons", convention="ascent")]
        orders = list(itertools.permutations(POP5))
        fns = {
            "lbow": lambda s: appendix_b_log_capital(
                s, mu, specs[0], population_size=5
            ),
            "ons": lambda s: appendix_b_log_capital(s, mu, specs[1], population_size=5),
            "ons-printed": lambda s: appendix_b_log_capital(
                s, mu, BetSpec("ons"), population_size=5
            ),
            "dkelly": lambda s: dkelly_log_capital(s, mu, specs, population_size=5),
            "gkelly": lambda s: gkelly_log_capital(s, mu, 6, population_size=5),
            "hgkelly": lambda s: hgkelly_log_capital(s, mu, 5, 0.5, population_size=5),
        }
        for name, fn in fns.items():
            acc = [0.0] * 5
            for order in orders:
                path = fn(order)
                for t in range(5):
                    acc[t] += math.exp(path[t]) / len(orders)
            for t, val in enumerate(acc, start=1):
                self.assertAlmostEqual(val, 1.0, delta=1e-11, msg=f"{name} t={t}")
        n = 5
        plus = [0.0] * n
        minus = [0.0] * n
        for order in orders:
            run = conbo_log_capital(
                order, 0.1, specs[0], candidates=[mu], population_size=5, grid_size=20
            )
            for t in range(n):
                plus[t] += math.exp(run.log_plus[0][t]) / len(orders)
                minus[t] += math.exp(run.log_minus[0][t]) / len(orders)
        for t in range(n):
            self.assertAlmostEqual(plus[t], 1.0, delta=1e-11)
            self.assertAlmostEqual(minus[t], 1.0, delta=1e-11)


class KellyTests(unittest.TestCase):
    """dKelly, gKelly and hgKelly: definitions and the relations of B.6."""

    def test_gkelly_is_the_direct_average_of_constant_bet_products(self) -> None:
        """Grid Kelly equals ``(1/G) sum_g prod (1 + lambda^g (X - m))`` (1e-12)."""
        rng = random.Random(12)
        for g in (2, 3, 9):
            m = 0.4
            x = [rng.random() for _ in range(10)]
            lo, hi = -1 / (1 - m), 1 / m
            lams = [lo + (hi - lo) * j / (g - 1) for j in range(g)]
            got = gkelly_log_capital(x, m, g)
            for t in range(1, len(x) + 1):
                direct = (
                    sum(math.prod(1 + lam * (v - m) for v in x[:t]) for lam in lams) / g
                )
                self.assertTrue(_close(math.exp(got[t - 1]), direct, 1e-11))

    def test_gkelly_two_points_are_the_end_points(self) -> None:
        """With ``G = 2`` the grid is ``{-1/(1 - m), 1/m}`` (one draw, by hand)."""
        m, v = 0.4, 0.9
        direct = 0.5 * ((1 - (v - m) / (1 - m)) + (1 + (v - m) / m))
        got = math.exp(gkelly_log_capital([v], m, 2)[0])
        self.assertTrue(_close(got, direct))

    def test_hgkelly_is_the_direct_formula(self) -> None:
        """Hedged grid Kelly equals the printed sum of two grid averages (1e-12)."""
        rng = random.Random(13)
        for g, theta in ((1, 0.5), (4, 0.5), (5, 0.2)):
            m = 0.45
            x = [rng.random() for _ in range(9)]
            got = hgkelly_log_capital(x, m, g, theta)
            for t in range(1, len(x) + 1):
                plus = sum(
                    math.prod(1 + (j / g) / m * (v - m) for v in x[:t])
                    for j in range(1, g + 1)
                )
                minus = sum(
                    math.prod(1 - (j / g) / (1 - m) * (v - m) for v in x[:t])
                    for j in range(1, g + 1)
                )
                direct = theta / g * plus + (1 - theta) / g * minus
                self.assertTrue(_close(math.exp(got[t - 1]), direct, 1e-11))

    def test_hgkelly_theta_one_keeps_only_the_plus_side(self) -> None:
        """``theta = 1`` removes the minus side (1e-12)."""
        x = [0.7, 0.2, 0.9]
        m, g = 0.5, 4
        got = hgkelly_log_capital(x, m, g, 1.0)
        direct = (
            sum(
                math.prod(1 + (j / g) / m * (v - m) for v in x) for j in range(1, g + 1)
            )
            / g
        )
        self.assertTrue(_close(math.exp(got[-1]), direct, 1e-11))

    def test_dkelly_with_one_strategy_is_that_strategy(self) -> None:
        """A mixture of one strategy is its own capital (1e-12)."""
        rng = random.Random(14)
        x = [rng.random() for _ in range(15)]
        for _, spec in _spec_list():
            a = dkelly_log_capital(x, 0.45, [spec])
            b = appendix_b_log_capital(x, 0.45, spec)
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-12)

    def test_jensen_inequality_of_dkelly(self) -> None:
        """``log K^dKelly > (1/D) sum_d log K^d`` when the capitals differ (page 43)."""
        rng = random.Random(15)
        specs = [
            BetSpec("lbow"),
            BetSpec("ons", convention="ascent"),
            BetSpec("agrapa"),
        ]
        for m in (0.3, 0.5, 0.7):
            x = [rng.betavariate(5, 3) for _ in range(25)]
            mix = dkelly_log_capital(x, m, specs)
            comps = [appendix_b_log_capital(x, m, s) for s in specs]
            for t in range(25):
                avg = sum(c[t] for c in comps) / 3
                self.assertGreaterEqual(mix[t], avg - 1e-12)
            self.assertTrue(all(mix[t] > sum(c[t] for c in comps) / 3 for t in (5, 24)))
        same = dkelly_log_capital(x, 0.5, [specs[0], specs[0]])
        base = appendix_b_log_capital(x, 0.5, specs[0])
        for u, v in zip(same, base, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-12)

    def test_hgkelly_is_convex_in_m_and_its_set_an_interval(self) -> None:
        """Proposition 5: convex in ``m``, so ``{K < 1/alpha}`` is an interval."""
        rng = random.Random(16)
        for _ in range(6):
            x = [
                rng.betavariate(rng.choice((2, 6)), 4)
                for _ in range(rng.randint(3, 14))
            ]
            grid = [0.02 + 0.96 * j / 150 for j in range(151)]
            vals = [math.exp(hgkelly_log_capital(x, m, 6, 0.5)[-1]) for m in grid]
            for a, b, c in zip(vals, vals[1:], vals[2:], strict=False):
                self.assertGreaterEqual(a + c - 2 * b, -1e-9 * (a + b + c))
            for level in (2.0, 10.0, 20.0):
                idx = [i for i, v in enumerate(vals) if v < level]
                if idx:
                    self.assertEqual(idx, list(range(idx[0], idx[-1] + 1)))

    def test_validation(self) -> None:
        """Out-of-range arguments are refused."""
        with self.assertRaises(ValueError):
            gkelly_log_capital([0.5], 0.5, 1)
        with self.assertRaises(ValueError):
            hgkelly_log_capital([0.5], 0.5, 0)
        with self.assertRaises(ValueError):
            hgkelly_log_capital([0.5], 0.5, 3, 1.5)
        with self.assertRaises(ValueError):
            dkelly_log_capital([0.5], 0.5, [])
        with self.assertRaises(ValueError):
            appendix_b_confidence_sequence([0.5], 0.1, "mixture")
        with self.assertRaises(ValueError):
            appendix_b_log_capital([0.5, 0.5], 0.5, population_size=1)


class ConBoTests(unittest.TestCase):
    """ConBo: Algorithm 2 against a transcription, ranges and Corollary 1."""

    def test_capital_matches_a_transcription_of_algorithm_two(self) -> None:
        """``K^{CB+-}`` from the stored boundary bets, recomputed by hand (1e-12)."""
        rng = random.Random(17)
        x = [rng.betavariate(5, 3) for _ in range(25)]
        spec = BetSpec("lbow")
        cands = [0.2, 0.5, 0.62, 0.9]
        run = conbo_log_capital(x, 0.1, spec, candidates=cands, grid_size=50)
        for i, m in enumerate(cands):
            kp = km = 1.0
            for t, v in enumerate(x):
                lam_p = min(max(run.lower_bets[t], 0.0), spec.c / m)
                lam_m = min(abs(min(run.upper_bets[t], 0.0)), spec.c / (1 - m))
                kp *= 1 + lam_p * (v - m)
                km *= 1 - lam_m * (v - m)
                self.assertTrue(_close(math.exp(run.log_plus[i][t]), kp))
                self.assertTrue(_close(math.exp(run.log_minus[i][t]), km))
                top = max(0.5 * kp, 0.5 * km)
                self.assertTrue(_close(math.exp(run.log_capital[i][t]), top))

    def test_boundary_bets_are_the_strategy_against_the_previous_boundary(
        self,
    ) -> None:
        """``lambda_t^G(l_{t-1})`` equals the LBOW bet against ``l_{t-1}`` (1e-12)."""
        rng = random.Random(18)
        x = [rng.betavariate(4, 4) for _ in range(20)]
        spec = BetSpec("lbow")
        run = conbo_log_capital(x, 0.1, spec, grid_size=40)
        lows = (0.0, *run.lower[:-1])
        ups = (1.0, *run.upper[:-1])
        for t in range(20):
            lo = min(max(lows[t], 1e-6), 1 - 1e-6)
            up = min(max(ups[t], 1e-6), 1 - 1e-6)
            self.assertTrue(_close(run.lower_bets[t], lbow_bet(x[:t], lo, spec.c)))
            self.assertTrue(_close(run.upper_bets[t], lbow_bet(x[:t], up, spec.c)))
            self.assertTrue(
                -spec.c / (1 - lo) - 1e-9 <= run.lower_bets[t] <= spec.c / lo + 1e-9
            )

    def test_set_is_an_interval(self) -> None:
        """Corollary 1: ``{m : K_t^CB(m) < 1/alpha}`` is an interval (fine grid)."""
        rng = random.Random(19)
        fine = [j / 200 for j in range(201)]
        for spec in (BetSpec("lbow"), BetSpec("agrapa")):
            for _ in range(3):
                x = [rng.betavariate(5, 3) for _ in range(rng.randint(5, 25))]
                run = conbo_log_capital(
                    x, 0.1, spec, candidates=fine, grid_size=20, theta=0.5
                )
                for t in (len(x) // 2, len(x) - 1):
                    idx = [
                        j
                        for j in range(len(fine))
                        if run.log_capital[j][t] < math.log(10.0)
                    ]
                    if idx:
                        self.assertEqual(idx, list(range(idx[0], idx[-1] + 1)))

    def test_sequence_contains_the_hull_and_validation(self) -> None:
        """The reported sequence is nested under the running intersection."""
        x = [0.6, 0.7, 0.55, 0.65, 0.5, 0.62] * 4
        seq = conbo_confidence_sequence(x, 0.1, grid_size=50)
        raw = conbo_confidence_sequence(
            x, 0.1, grid_size=50, running_intersection=False
        )
        for lo, up, rl, ru in zip(
            seq.lower, seq.upper, raw.lower, raw.upper, strict=True
        ):
            self.assertTrue(lo >= rl and up <= ru)
        self.assertTrue(
            all(a <= b for a, b in zip(seq.lower, seq.lower[1:], strict=False))
        )
        with self.assertRaises(ValueError):
            conbo_log_capital(x, 0.1, theta=1.0)
        with self.assertRaises(ValueError):
            conbo_log_capital(x, 0.1, grid_size=1)
        with self.assertRaises(ValueError):
            conbo_log_capital(x, 1.5)


def _misses(order_list, fn) -> int:  # type: ignore[no-untyped-def]
    """Return the number of orders whose sequence ever misses the mean."""
    mu = math.fsum(order_list[0]) / len(order_list[0])
    return sum(0 if fn(order).covers(mu) else 1 for order in order_list)


class CoverageTests(unittest.TestCase):
    """Anytime coverage by exhaustive orders and by a seeded simulation."""

    def test_all_orders_of_a_six_point_population(self) -> None:
        """Over all 720 orders the share missing the mean is below alpha."""
        orders = list(itertools.permutations(POP6))
        spec = BetSpec("lbow")
        ons = BetSpec("ons", convention="ascent")
        grid = 24
        cases = {
            "lbow": lambda o: appendix_b_confidence_sequence(
                o, 0.2, "single", spec=spec, population_size=6, grid_size=grid
            ),
            "ons": lambda o: appendix_b_confidence_sequence(
                o, 0.2, "single", spec=ons, population_size=6, grid_size=grid
            ),
            "dkelly": lambda o: appendix_b_confidence_sequence(
                o, 0.2, "dkelly", population_size=6, grid_size=grid
            ),
            "gkelly": lambda o: appendix_b_confidence_sequence(
                o, 0.2, "gkelly", kelly_points=6, population_size=6, grid_size=grid
            ),
            "hgkelly": lambda o: appendix_b_confidence_sequence(
                o, 0.2, "hgkelly", kelly_points=5, population_size=6, grid_size=grid
            ),
            "conbo": lambda o: conbo_confidence_sequence(
                o, 0.2, spec, population_size=6, grid_size=grid
            ),
        }
        self.misses: dict[str, int] = {}
        for name, fn in cases.items():
            miss = _misses(orders, fn)
            self.misses[name] = miss
            self.assertLessEqual(miss, 0.2 * len(orders), msg=name)

    def test_seeded_simulation_with_replacement(self) -> None:
        """Miscoverage of independent draws is below alpha plus three MCSE."""
        reps, n, alpha = 80, 25, 0.1
        mu = 5 / 8
        rng = random.Random(2026)
        data = [[rng.betavariate(5, 3) for _ in range(n)] for _ in range(reps)]
        spec = BetSpec("lbow")
        cases = {
            "lbow": lambda x: appendix_b_confidence_sequence(
                x, alpha, "single", spec=spec, grid_size=40
            ),
            "ons-printed": lambda x: appendix_b_confidence_sequence(
                x, alpha, "single", spec=BetSpec("ons"), grid_size=40
            ),
            "ons-ascent": lambda x: appendix_b_confidence_sequence(
                x,
                alpha,
                "single",
                spec=BetSpec("ons", convention="ascent"),
                grid_size=40,
            ),
            "dkelly": lambda x: appendix_b_confidence_sequence(
                x, alpha, "dkelly", grid_size=40
            ),
            "gkelly": lambda x: appendix_b_confidence_sequence(
                x, alpha, "gkelly", kelly_points=8, grid_size=40
            ),
            "hgkelly": lambda x: appendix_b_confidence_sequence(
                x, alpha, "hgkelly", kelly_points=6, grid_size=40
            ),
            "conbo": lambda x: conbo_confidence_sequence(x, alpha, spec, grid_size=40),
        }
        mcse = math.sqrt(alpha * (1 - alpha) / reps)
        for name, fn in cases.items():
            seqs = [fn(x) for x in data]
            missed = sum(0 if s.covers(mu) else 1 for s in seqs) / reps
            self.assertLessEqual(missed, alpha + 3 * mcse, msg=name)
            widths = [s.widths[-1] for s in seqs]
            if name not in ("ons-printed",):
                self.assertLess(sum(widths) / reps, 0.6, msg=name)


class WithoutReplacementLimitTests(unittest.TestCase):
    """A huge population reproduces the independent-draw capital."""

    def test_huge_population_limit(self) -> None:
        """With ``N = 10^9`` each capital is within 1e-6 of the with-replacement one."""
        rng = random.Random(21)
        x = [rng.betavariate(5, 3) for _ in range(20)]
        for _, spec in _spec_list():
            a = appendix_b_log_capital(x, 0.55, spec)
            b = appendix_b_log_capital(x, 0.55, spec, population_size=10**9)
            for u, v in zip(a, b, strict=True):
                self.assertAlmostEqual(u, v, delta=1e-6)
        a = hgkelly_log_capital(x, 0.55, 5)
        b = hgkelly_log_capital(x, 0.55, 5, population_size=10**9)
        for u, v in zip(a, b, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-6)

    def test_impossible_candidate_gets_infinite_capital(self) -> None:
        """A candidate the draws contradict (``m_t > 1``) is rejected at once."""
        out = appendix_b_log_capital([0.1, 0.1, 0.1], 0.99, population_size=3)
        self.assertEqual(out[-1], math.inf)


if __name__ == "__main__":
    unittest.main()
