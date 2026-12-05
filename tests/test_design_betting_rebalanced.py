"""Tests for the sequentially rebalanced portfolio of Appendix B.8.

No fixture of the roadmap covers it, so every expected number is the
recursion (48) of Waudby-Smith and Ramdas (page 45 of arXiv:2010.09686v7,
read from the page image) transcribed independently in the tests: exact
fractions for dyadic bets and weights, the one-step recursion over the bets
of the existing strategies, the closed form printed on page 44 for the case
of never rebalancing, and the existing dKelly, gKelly and single-strategy
capitals as the special cases the paper says SRP contains. The martingale
property is checked by exact enumeration of all draw sequences of a
four-point law and of all orders of a five-point population, coverage by all
orders of a six-point population and one seeded simulation.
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
    appendix_b_log_capital,
    dkelly_log_capital,
    gkelly_log_capital,
    srp_confidence_sequence,
    srp_grid_log_capital,
    srp_log_capital,
    srp_log_capital_from_rule,
    srp_weights,
)

REL = 1e-12
SUPPORT = (0.0, 0.25, 0.6, 1.0)
PROBS = (0.3, 0.2, 0.4, 0.1)
MEAN = math.fsum(p * v for p, v in zip(PROBS, SUPPORT, strict=True))
POP5 = (0.0, 0.15, 0.4, 0.7, 1.0)
POP6 = (0.05, 0.2, 0.35, 0.6, 0.85, 1.0)
SPECS = [BetSpec("lbow"), BetSpec("ons", convention="ascent"), BetSpec("agrapa")]
THETA = (0.5, 0.3, 0.2)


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


def _recursion(
    x: tuple[float, ...],
    m: float,
    bets: list[tuple[float, ...]],
    weights: list[tuple[float, ...]],
) -> list[float]:
    """Return ``log K_t`` of recursion (48) from per-step bets and weights."""
    k = 1.0
    out = []
    for t, v in enumerate(x):
        k *= math.fsum(
            w * (1.0 + lam * (v - m))
            for w, lam in zip(weights[t], bets[t], strict=True)
        )
        out.append(math.log(k) if k > 0 else -math.inf)
    return out


def _component_bets(
    x: tuple[float, ...], m: float, specs: list[BetSpec]
) -> list[tuple[float, ...]]:
    """Return the per-step bets of each strategy, from the existing code."""
    series = [appendix_b_bets(x, m, s) for s in specs]
    return [tuple(s[t] for s in series) for t in range(len(x))]


class RecursionTests(unittest.TestCase):
    """Equation (48) against independent transcriptions."""

    def test_exact_fractions_for_dyadic_bets_and_weights(self) -> None:
        """Equation (48) in exact fractions for a rule with ``D_t`` 2, 1, 2."""
        x = (Fraction(1, 4), Fraction(3, 4), Fraction(1, 2), Fraction(0))
        m = Fraction(1, 2)

        def rule(previous: tuple[float, ...], m_t: float):  # type: ignore[no-untyped-def]
            t = len(previous)
            if t == 1:
                return [(1.0, 0.5)]
            return [(0.25, 1.5), (0.75, -0.75)]

        shape = {0: (Fraction(1, 4), Fraction(3, 4)), 1: (Fraction(1),)}
        bet = {0: (Fraction(3, 2), Fraction(-3, 4)), 1: (Fraction(1, 2),)}
        k = Fraction(1)
        want = []
        for t, v in enumerate(x):
            key = 1 if t == 1 else 0
            k *= sum(
                w * (1 + lam * (v - m))
                for w, lam in zip(shape[key], bet[key], strict=True)
            )
            want.append(float(k))
        got = srp_log_capital_from_rule([float(v) for v in x], 0.5, rule)
        for t, (g, w) in enumerate(zip(got, want, strict=True)):
            self.assertAlmostEqual(math.exp(g), w, delta=1e-15, msg=f"t={t}")

    def test_hand_computation_of_two_steps(self) -> None:
        """Two steps of (48) by hand: rebalancing changes the second factor."""

        # m = 1/2, bets +1 and -1 with weights 1/2, X = (1, 1).
        # step 1: 1/2 (1 + 1/2) + 1/2 (1 - 1/2) = 1
        # step 2 with rebalancing: again 1; without: capitals 3/2 and 1/2 so the
        # weights are 3/4 and 1/4 and the factor is 3/4 * 3/2 + 1/4 * 1/2 = 5/4.
        def rule(previous: tuple[float, ...], m_t: float):  # type: ignore[no-untyped-def]
            return [(0.5, 1.0), (0.5, -1.0)]

        got = srp_log_capital_from_rule([1.0, 1.0], 0.5, rule)
        self.assertAlmostEqual(math.exp(got[0]), 1.0, delta=1e-15)
        self.assertAlmostEqual(math.exp(got[1]), 1.0, delta=1e-15)

        def buy_hold(previous: tuple[float, ...], m_t: float):  # type: ignore[no-untyped-def]
            if not previous:
                return [(0.5, 1.0), (0.5, -1.0)]
            return [(0.75, 1.0), (0.25, -1.0)]

        hold = srp_log_capital_from_rule([1.0, 1.0], 0.5, buy_hold)
        self.assertAlmostEqual(math.exp(hold[1]), 1.25, delta=1e-15)

    def test_spec_portfolio_matches_a_transcription_of_the_recursion(self) -> None:
        """``tilt = 0`` is (48) with the fixed weights and the strategies' bets."""
        rng = random.Random(8)
        for _ in range(12):
            m = rng.uniform(0.2, 0.8)
            x = tuple(rng.random() for _ in range(rng.randint(3, 18)))
            bets = _component_bets(x, m, SPECS)
            weights = [THETA] * len(x)
            want = _recursion(x, m, bets, weights)
            got = srp_log_capital(x, m, SPECS, weights=THETA, tilt=0.0)
            for g, w in zip(got, want, strict=True):
                self.assertTrue(_close(g, w), msg=f"{g} {w}")

    def test_no_rebalancing_is_the_closed_form_of_page_44(self) -> None:
        """``tilt = 1`` gives ``sum_d theta_d prod (1 + lambda^d (X - m))``."""
        rng = random.Random(9)
        for _ in range(12):
            m = rng.uniform(0.2, 0.8)
            x = tuple(rng.random() for _ in range(rng.randint(3, 18)))
            paths = [appendix_b_log_capital(x, m, s) for s in SPECS]
            got = srp_log_capital(x, m, SPECS, weights=THETA, tilt=1.0)
            for t in range(len(x)):
                direct = math.fsum(
                    w * math.exp(p[t]) for w, p in zip(THETA, paths, strict=True)
                )
                self.assertTrue(_close(got[t], math.log(direct)))

    def test_special_cases_named_by_the_paper(self) -> None:
        """One portion is the strategy, no rebalancing is dKelly and gKelly.

        All weight on one portion gives that portion, for every tilt.
        """
        rng = random.Random(10)
        x = tuple(rng.betavariate(5, 3) for _ in range(20))
        m = 0.55
        for spec in SPECS:
            one = srp_log_capital(x, m, [spec])
            alone = appendix_b_log_capital(x, m, spec)
            for a, b in zip(one, alone, strict=True):
                self.assertTrue(_close(a, b))
        d_srp = srp_log_capital(x, m, SPECS, tilt=1.0)
        d_kelly = dkelly_log_capital(x, m, SPECS)
        g_srp = srp_grid_log_capital(x, m, 7, tilt=1.0)
        g_kelly = gkelly_log_capital(x, m, 7)
        for a, b, c, d in zip(d_srp, d_kelly, g_srp, g_kelly, strict=True):
            self.assertTrue(_close(a, b))
            self.assertTrue(_close(c, d))
        for tilt in (0.0, 0.5, 2.0):
            conc = srp_log_capital(x, m, SPECS, weights=(0.0, 1.0, 0.0), tilt=tilt)
            alone = appendix_b_log_capital(x, m, SPECS[1])
            for a, b in zip(conc, alone, strict=True):
                self.assertTrue(_close(a, b))

    def test_without_replacement_special_cases(self) -> None:
        """The special cases also hold with the conditional means of (33)."""
        order = (0.4, 1.0, 0.0, 0.7, 0.15)
        mu = math.fsum(POP5) / 5
        a = srp_log_capital(order, mu, SPECS, tilt=1.0, population_size=5)
        b = dkelly_log_capital(order, mu, SPECS, population_size=5)
        c = srp_grid_log_capital(order, mu, 6, tilt=1.0, population_size=5)
        d = gkelly_log_capital(order, mu, 6, population_size=5)
        for p, q, r, s in zip(a, b, c, d, strict=True):
            self.assertTrue(_close(p, q))
            self.assertTrue(_close(r, s))

    def test_rebalancing_changes_the_capital(self) -> None:
        """Full rebalancing and no rebalancing differ on one sample."""
        x = (0.1, 0.7, 0.3, 1.0, 0.0, 0.45, 0.8, 0.2)
        full = srp_log_capital(x, 0.4, SPECS, tilt=0.0)
        none = srp_log_capital(x, 0.4, SPECS, tilt=1.0)
        half = srp_log_capital(x, 0.4, SPECS, tilt=0.5)
        self.assertGreater(abs(full[-1] - none[-1]), 1e-3)
        self.assertNotEqual(half[-1], full[-1])
        self.assertNotEqual(half[-1], none[-1])

    def test_impossible_and_pinned_candidates(self) -> None:
        """A candidate the draws contradict gets infinite capital."""
        out = srp_log_capital([0.1, 0.1, 0.1], 0.99, SPECS, population_size=3)
        self.assertEqual(out[-1], math.inf)

    def test_huge_population_limit(self) -> None:
        """``N = 10^9`` reproduces the independent-draw capital within 1e-6."""
        rng = random.Random(21)
        x = [rng.betavariate(5, 3) for _ in range(20)]
        a = srp_log_capital(x, 0.55, SPECS, weights=THETA, tilt=0.3)
        b = srp_log_capital(
            x, 0.55, SPECS, weights=THETA, tilt=0.3, population_size=10**9
        )
        for u, v in zip(a, b, strict=True):
            self.assertAlmostEqual(u, v, delta=1e-6)


class WeightTests(unittest.TestCase):
    """The weights are convex and predictable and follow ``theta K^eta``."""

    def test_weights_follow_the_definition(self) -> None:
        """``theta_t^d`` is ``theta_d (K_{t-1}^d)^eta`` normalised."""
        rng = random.Random(11)
        x = tuple(rng.random() for _ in range(12))
        m = 0.45
        paths = [appendix_b_log_capital(x, m, s) for s in SPECS]
        for eta in (0.0, 0.5, 1.0, 2.0):
            got = srp_weights(x, m, SPECS, weights=THETA, tilt=eta)
            for t in range(len(x)):
                prev = [0.0 if t == 0 else p[t - 1] for p in paths]
                raw = [w * math.exp(eta * c) for w, c in zip(THETA, prev, strict=True)]
                for g, r in zip(got[t], raw, strict=True):
                    self.assertTrue(_close(g, r / math.fsum(raw)))
                self.assertAlmostEqual(math.fsum(got[t]), 1.0, delta=1e-14)

    def test_weights_are_predictable(self) -> None:
        """Weights of step ``t`` do not change when later draws change."""
        rng = random.Random(12)
        x = tuple(rng.random() for _ in range(14))
        y = x[:7] + tuple(rng.random() for _ in range(7))
        full = srp_weights(x, 0.5, SPECS, tilt=0.7)
        other = srp_weights(y, 0.5, SPECS, tilt=0.7)
        for t in range(8):
            for a, b in zip(full[t], other[t], strict=True):
                self.assertEqual(a, b)

    def test_rule_sees_only_the_past(self) -> None:
        """The rule is called with ``X_1, ..., X_{t-1}`` and the null mean."""
        seen: list[tuple[int, float]] = []

        def rule(previous: tuple[float, ...], m_t: float):  # type: ignore[no-untyped-def]
            seen.append((len(previous), m_t))
            return [(1.0, 0.0)]

        srp_log_capital_from_rule([0.2, 0.9, 0.5], 0.5, rule)
        self.assertEqual([k for k, _ in seen], [0, 1, 2])
        self.assertTrue(all(m == 0.5 for _, m in seen))


class MartingaleTests(unittest.TestCase):
    """The capital is a nonnegative martingale under the null."""

    def _expectations(self, n: int, log_path) -> list[float]:  # type: ignore[no-untyped-def]
        """Return ``E[K_t]`` for ``t = 1..n`` by enumerating all sequences."""
        acc = [0.0] * n
        for seq, prob in _sequences(n):
            path = log_path(seq)
            for t in range(n):
                acc[t] += prob * math.exp(path[t])
        return acc

    def test_expectation_one_by_enumeration(self) -> None:
        """``E[K_t(mu)] = 1`` over all 4^5 sequences for several tilts."""
        for eta in (0.0, 0.5, 1.0, 2.0):
            cases = {
                "spec": lambda s, eta=eta: srp_log_capital(
                    s, MEAN, SPECS, weights=THETA, tilt=eta
                ),
                "grid": lambda s, eta=eta: srp_grid_log_capital(
                    s, MEAN, 6, weights=(0.1, 0.1, 0.2, 0.2, 0.2, 0.2), tilt=eta
                ),
            }
            for name, fn in cases.items():
                for t, val in enumerate(self._expectations(5, fn), start=1):
                    self.assertAlmostEqual(
                        val, 1.0, delta=1e-12, msg=f"{name} tilt={eta} t={t}"
                    )

    def test_rule_with_varying_portions_has_expectation_one(self) -> None:
        """A rule with ``D_t`` depending on the past and weights on the data."""

        def rule(previous: tuple[float, ...], m_t: float):  # type: ignore[no-untyped-def]
            hi = 1.0 / m_t
            lo = -1.0 / (1.0 - m_t)
            if not previous:
                return [(1.0, 0.4 * hi)]
            tilt = 0.2 + 0.6 * previous[-1]
            if len(previous) % 2 == 0:
                return [(tilt, 0.9 * hi), (1.0 - tilt, 0.9 * lo), (0.0, 0.0)]
            return [(tilt, 0.3 * hi), (1.0 - tilt, 0.5 * lo)]

        for t, val in enumerate(
            self._expectations(5, lambda s: srp_log_capital_from_rule(s, MEAN, rule)),
            start=1,
        ):
            self.assertAlmostEqual(val, 1.0, delta=1e-12, msg=f"t={t}")

    def test_without_replacement_all_orders(self) -> None:
        """``E[K_t^WoR(mu)] = 1`` over all 120 orders of a five-point population."""
        mu = math.fsum(POP5) / 5
        orders = list(itertools.permutations(POP5))
        fns = {
            "spec-full": lambda s: srp_log_capital(
                s, mu, SPECS[:2], tilt=0.0, population_size=5
            ),
            "spec-half": lambda s: srp_log_capital(
                s, mu, SPECS, weights=THETA, tilt=0.5, population_size=5
            ),
            "grid-full": lambda s: srp_grid_log_capital(
                s, mu, 5, tilt=0.0, population_size=5
            ),
        }
        for name, fn in fns.items():
            acc = [0.0] * 5
            for order in orders:
                path = fn(order)
                for t in range(5):
                    acc[t] += math.exp(path[t]) / len(orders)
            for t, val in enumerate(acc, start=1):
                self.assertAlmostEqual(val, 1.0, delta=1e-11, msg=f"{name} t={t}")


class CoverageTests(unittest.TestCase):
    """Anytime coverage by exhaustive orders and by a seeded simulation."""

    def test_all_orders_of_a_six_point_population(self) -> None:
        """Over all 720 orders the share missing the mean is below alpha."""
        orders = list(itertools.permutations(POP6))
        mu = math.fsum(POP6) / 6
        cases = {
            "srp-full": dict(specs=SPECS[:2], tilt=0.0),
            "srp-grid": dict(kelly_points=5, tilt=0.5),
        }
        for name, kw in cases.items():
            miss = sum(
                0
                if srp_confidence_sequence(
                    o,
                    0.2,
                    population_size=6,
                    grid_size=20,
                    **kw,  # type: ignore[arg-type]
                ).covers(mu)
                else 1
                for o in orders
            )
            self.assertLessEqual(miss, 0.2 * len(orders), msg=name)

    def test_seeded_simulation_with_replacement(self) -> None:
        """Miscoverage of independent draws is below alpha plus three MCSE."""
        reps, n, alpha = 60, 25, 0.1
        mu = 5 / 8
        rng = random.Random(2026)
        data = [[rng.betavariate(5, 3) for _ in range(n)] for _ in range(reps)]
        mcse = math.sqrt(alpha * (1 - alpha) / reps)
        for name, kw in {
            "spec": dict(weights=THETA, tilt=0.0),
            "grid": dict(kelly_points=6, tilt=0.3),
        }.items():
            seqs = [
                srp_confidence_sequence(x, alpha, grid_size=40, **kw)  # type: ignore[arg-type]
                for x in data
            ]
            missed = sum(0 if s.covers(mu) else 1 for s in seqs) / reps
            self.assertLessEqual(missed, alpha + 3 * mcse, msg=name)
            self.assertLess(sum(s.widths[-1] for s in seqs) / reps, 0.6, msg=name)


class ValidationTests(unittest.TestCase):
    """Argument checks."""

    def test_rule_must_return_convex_weights_and_bets_in_range(self) -> None:
        """Bad weights or an out-of-range bet raise ``ValueError``."""
        x = [0.2, 0.9]
        with self.assertRaises(ValueError):
            srp_log_capital_from_rule(x, 0.5, lambda p, m: [(0.4, 0.0), (0.4, 0.0)])
        with self.assertRaises(ValueError):
            srp_log_capital_from_rule(x, 0.5, lambda p, m: [(1.1, 0.0), (-0.1, 0.0)])
        with self.assertRaises(ValueError):
            srp_log_capital_from_rule(x, 0.5, lambda p, m: [(1.0, 2.5)])
        with self.assertRaises(ValueError):
            srp_log_capital_from_rule(x, 0.5, lambda p, m: [(1.0, -2.5)])
        with self.assertRaises(ValueError):
            srp_log_capital_from_rule(x, 0.5, lambda p, m: [])
        with self.assertRaises(ValueError):
            srp_log_capital_from_rule(x, 0.5, lambda p, m: [(1.0, math.nan)])

    def test_other_arguments(self) -> None:
        """Weights, tilt, grid and option errors."""
        x = [0.2, 0.9]
        with self.assertRaises(ValueError):
            srp_log_capital(x, 0.5, SPECS, weights=(0.5, 0.5))
        with self.assertRaises(ValueError):
            srp_log_capital(x, 0.5, SPECS, weights=(0.5, 0.6, -0.1))
        with self.assertRaises(ValueError):
            srp_log_capital(x, 0.5, SPECS, weights=(0.5, 0.3, 0.3))
        with self.assertRaises(ValueError):
            srp_log_capital(x, 0.5, SPECS, tilt=-1.0)
        with self.assertRaises(ValueError):
            srp_log_capital(x, 0.5, [])
        with self.assertRaises(ValueError):
            srp_log_capital(x, 1.5, SPECS)
        with self.assertRaises(ValueError):
            srp_grid_log_capital(x, 0.5, 1)
        with self.assertRaises(ValueError):
            srp_confidence_sequence(x, specs=SPECS, kelly_points=4)
        with self.assertRaises(ValueError):
            srp_confidence_sequence(x, grid_size=1)
        with self.assertRaises(ValueError):
            srp_confidence_sequence(x, grid_size=100_001)
        with self.assertRaises(ValueError):
            srp_confidence_sequence(x, 1.0)
        with self.assertRaises(ValueError):
            srp_log_capital(x, 0.5, SPECS, population_size=1)


if __name__ == "__main__":
    unittest.main()
