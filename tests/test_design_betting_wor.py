"""Tests for betting sequences without replacement and the protocol link.

No fixture of the roadmap covers these constructions, so the expected values
are formulas of Section 5 and Appendix B of Waudby-Smith and Ramdas
recomputed independently in the tests (exact rational arithmetic for the
capital process), exact enumeration of all orders of small finite populations
(the martingale property, the coverage of the confidence sequences, the
final-draw confinement), identities between the GRAPA and approximate GRAPA
bets, the large-population limit against the with-replacement code, and one
seeded simulation used only as an independent check within Monte Carlo
standard errors. The protocol-link tests check that the fingerprint is
stable across runs and changes with every setting.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
import unittest
from fractions import Fraction
from statistics import NormalDist

from uncertis.measurement.design import (
    BettingPlan,
    ExperimentProtocol,
    ProtocolFactor,
    agrapa_bet,
    attach_betting_plan,
    attach_sequential_plan,
    betting_plan,
    betting_plan_of,
    futility_boundaries,
    grapa_bet,
    hedged_capital_confidence_sequence,
    hedged_capital_log_process,
    one_sided_futility_plan,
    run_betting_plan,
    sequential_plan,
    sequential_plan_of,
    wor_bets,
    wor_conditional_mean,
    wor_confidence_sequence,
    wor_hedged_confidence_sequence,
    wor_hedged_log_capital,
    wor_log_capital,
    wor_log_capital_from_bets,
)

REL = 1e-12
POP5 = (0.0, 0.15, 0.4, 0.7, 1.0)
POP6 = (0.05, 0.2, 0.35, 0.6, 0.85, 1.0)


def _mean(values: tuple[float, ...]) -> float:
    """Return the mean of ``values`` summed exactly."""
    return math.fsum(values) / len(values)


def _orders(population: tuple[float, ...]) -> list[tuple[float, ...]]:
    """Return the population in every one of its ``N!`` orders."""
    return [
        tuple(population[i] for i in perm)
        for perm in itertools.permutations(range(len(population)))
    ]


def _mcse_bound(rate: float, reps: int) -> float:
    """Return three Monte Carlo standard errors of a share ``rate``."""
    return 3.0 * math.sqrt(max(rate * (1.0 - rate), 1e-12) / reps)


class CapitalProcessTests(unittest.TestCase):
    """Equations (32) to (34): the conditional mean and the capital."""

    def test_conditional_mean_equation_33(self) -> None:
        """m_t = (N m - sum of earlier draws) / (N - t + 1), rational check."""
        m = Fraction(1, 2)
        draws = [Fraction(3, 5), Fraction(1, 5), Fraction(4, 5)]
        expected = [Fraction(1, 2), Fraction(7, 15), Fraction(3, 5), Fraction(2, 5)]
        for t in range(1, 5):
            got = wor_conditional_mean(0.5, float(sum(draws[: t - 1])), t, 4)
            exact = (4 * m - sum(draws[: t - 1], Fraction(0))) / (4 - t + 1)
            self.assertEqual(exact, expected[t - 1])
            self.assertAlmostEqual(got, float(exact), delta=1e-15)

    def test_capital_equation_34_exact_rationals(self) -> None:
        """K_t = prod (1 + lambda_i (X_i - m_i)) equals the Fraction product."""
        x = [Fraction(3, 5), Fraction(1, 5), Fraction(4, 5), Fraction(2, 5)]
        lam = [Fraction(3, 10), Fraction(-1, 5), Fraction(1, 2), Fraction(1, 10)]
        m = Fraction(1, 2)
        exact: list[Fraction] = []
        k = Fraction(1)
        for t in range(1, 5):
            m_t = (4 * m - sum(x[: t - 1], Fraction(0))) / (4 - t + 1)
            k *= 1 + lam[t - 1] * (x[t - 1] - m_t)
            exact.append(k)
        got = wor_log_capital_from_bets(
            [float(v) for v in x], 4, 0.5, [float(v) for v in lam]
        )
        for g, e in zip(got, exact, strict=True):
            self.assertAlmostEqual(math.exp(g), float(e), delta=REL * float(e))

    def test_bets_must_stay_inside_the_allowed_interval(self) -> None:
        """A bet at or beyond 1/m_t is refused (Proposition 4)."""
        with self.assertRaises(ValueError):
            wor_log_capital_from_bets([0.6, 0.2], 4, 0.5, [2.0, 0.0])
        with self.assertRaises(ValueError):
            wor_log_capital_from_bets([0.6, 0.2], 4, 0.5, [-2.0, 0.0])
        with self.assertRaises(ValueError):
            wor_log_capital_from_bets([0.6, 0.2], 4, 0.5, [0.0])

    def test_impossible_candidate_has_infinite_capital(self) -> None:
        """A mean the draws contradict is rejected: m_t leaves [0, 1]."""
        # N = 3 draws 1, 1: mean must be at least 2/3, so m = 0.3 is impossible.
        logs = wor_log_capital([1.0, 1.0], 3, 0.3)
        self.assertEqual(logs[-1], math.inf)
        # Pinned m_t = 0 with a positive draw is a contradiction too.
        self.assertEqual(wor_log_capital([0.5], 2, 0.0)[-1], math.inf)
        # Pinned and consistent: all-zero population with m = 0 gives capital 1.
        self.assertEqual(wor_log_capital([0.0, 0.0, 0.0], 3, 0.0), (0.0, 0.0, 0.0))

    def test_final_draw_identity(self) -> None:
        """At t = N, m_N = X_N + N (m - mu), so m_N is the draw at the truth."""
        for order in _orders(POP5)[:30]:
            mu = _mean(order)
            total = math.fsum(order[:-1])
            self.assertAlmostEqual(
                wor_conditional_mean(mu, total, 5, 5), order[-1], delta=1e-13
            )
            m = mu + 0.01
            self.assertAlmostEqual(
                wor_conditional_mean(m, total, 5, 5),
                order[-1] + 5 * (m - mu),
                delta=1e-13,
            )


class MartingaleEnumerationTests(unittest.TestCase):
    """Proposition 4 by exact enumeration of all N! orders."""

    def _paths(
        self, population: tuple[float, ...], kind: str
    ) -> dict[tuple[float, ...], list[float]]:
        """Return the capital path (starting at 1) of every order at m = mu."""
        n = len(population)
        mu = _mean(population)
        out: dict[tuple[float, ...], list[float]] = {}
        for order in _orders(population):
            if kind in ("agrapa", "grapa"):
                logs = wor_log_capital(order, n, mu, strategy=kind)
            else:
                tilde = wor_hedged_confidence_sequence(order, n, 0.05, grid_size=2).bets
                bets: list[float] = []
                total = 0.0
                for t, (v, lam) in enumerate(zip(order, tilde, strict=True), start=1):
                    m_t = wor_conditional_mean(mu, total, t, n)
                    if kind == "plus":
                        bets.append(min(abs(lam), 0.5 / m_t) if m_t > 1e-9 else 0.0)
                    else:
                        bets.append(
                            -min(abs(lam), 0.5 / (1.0 - m_t)) if m_t < 1 - 1e-9 else 0.0
                        )
                    total += v
                logs = wor_log_capital_from_bets(order, n, mu, bets)
            out[order] = [1.0] + [math.exp(v) for v in logs]
        return out

    def _assert_martingale(self, population: tuple[float, ...], kind: str) -> float:
        """Assert E[K_t | F_{t-1}] = K_{t-1} for every prefix; return max gap."""
        n = len(population)
        paths = self._paths(population, kind)
        worst = 0.0
        for t in range(1, n + 1):
            groups: dict[tuple[float, ...], list[float]] = {}
            parent: dict[tuple[float, ...], float] = {}
            for order, path in paths.items():
                groups.setdefault(order[: t - 1], []).append(path[t])
                parent[order[: t - 1]] = path[t - 1]
            for prefix, values in groups.items():
                self.assertEqual(len(values), math.factorial(n - t + 1))
                gap = abs(math.fsum(values) / len(values) - parent[prefix])
                worst = max(worst, gap / parent[prefix])
        self.assertLess(worst, 1e-12)
        for path in paths.values():
            self.assertTrue(all(k > 0.0 for k in path))
        return worst

    def test_agrapa_capital_is_a_nonnegative_martingale(self) -> None:
        """Prop. 4: aGRAPA capital at the true mean, all 120 orders."""
        self._assert_martingale(POP5, "agrapa")

    def test_grapa_capital_is_a_nonnegative_martingale(self) -> None:
        """Prop. 4: GRAPA capital at the true mean, all 120 orders."""
        self._assert_martingale(POP5, "grapa")

    def test_hedged_sides_are_martingales_and_max_is_a_supermartingale(self) -> None:
        """Theorem 4 inputs: both one-sided products martingale; max <= sum."""
        self._assert_martingale(POP5, "plus")
        self._assert_martingale(POP5, "minus")
        mu = _mean(POP5)
        for t in range(1, 6):
            total = 0.0
            for order in _orders(POP5):
                logs = wor_hedged_log_capital(order, 5, mu, 0.05)
                total += math.exp(logs[t - 1])
            self.assertLessEqual(total / 120.0, 1.0 + 1e-12)

    def test_unit_expectation_of_capital_at_every_time(self) -> None:
        """E[K_t(mu)] = 1 over the uniform order, six-point population."""
        mu = _mean(POP6)
        orders = _orders(POP6)
        for strategy in ("agrapa",):
            sums = [0.0] * 6
            for order in orders:
                for t, v in enumerate(wor_log_capital(order, 6, mu, strategy=strategy)):
                    sums[t] += math.exp(v)
            for s in sums:
                self.assertAlmostEqual(s / len(orders), 1.0, delta=1e-12)


class CoverageEnumerationTests(unittest.TestCase):
    """Coverage of the confidence sequences over every order."""

    def _check(
        self, population: tuple[float, ...], builder: object, alpha: float
    ) -> None:
        """Assert coverage at all times in every order and the Ville bound."""
        n = len(population)
        mu = _mean(population)
        orders = _orders(population)
        missed = 0
        for order in orders:
            cs = builder(order)  # type: ignore[operator]
            if not cs.covers(mu):
                missed += 1
            lo, up = cs.interval()
            self.assertLessEqual(up - lo, 1.0 / n + 2.0 / cs.grid_size + 1e-12)
        self.assertLessEqual(missed / len(orders), alpha)

    def test_agrapa_sequence_covers_in_all_orders_and_ends_within_one_cell(
        self,
    ) -> None:
        """Six-point population, 720 orders, aGRAPA at alpha 0.1 and 0.5."""
        for alpha in (0.1, 0.5):
            self._check(
                POP6,
                lambda o, a=alpha: wor_confidence_sequence(
                    o, 6, a, strategy="agrapa", grid_size=40
                ),
                alpha,
            )

    def test_hedged_sequence_covers_in_all_orders(self) -> None:
        """Six-point population, 720 orders, hedged Theorem 4 sequence."""
        for alpha in (0.1, 0.5):
            self._check(
                POP6,
                lambda o, a=alpha: wor_hedged_confidence_sequence(
                    o, 6, a, grid_size=40
                ),
                alpha,
            )

    def test_grapa_sequence_covers_in_all_orders(self) -> None:
        """Five-point population, 120 orders, GRAPA at alpha 0.2."""
        self._check(
            POP5,
            lambda o: wor_confidence_sequence(
                o, 5, 0.2, strategy="grapa", grid_size=30
            ),
            0.2,
        )

    def test_population_exhausted_confines_the_mean_to_one_over_n(self) -> None:
        """At t = N the set lies in [mu - X_N/N, mu + (1 - X_N)/N], width 1/N.

        This is what the printed capital implies (m_N = X_N + N (m - mu) must
        lie in [0, 1]); it does not collapse to the single point mu.
        """
        n = 5
        mu = _mean(POP5)
        g = 200
        for order in _orders(POP5)[::7]:
            cs = wor_confidence_sequence(order, n, 0.05, grid_size=g)
            lo, up = cs.interval()
            self.assertGreaterEqual(lo, mu - order[-1] / n - 1.0 / g - 1e-12)
            self.assertLessEqual(up, mu + (1.0 - order[-1]) / n + 1.0 / g + 1e-12)
            self.assertLessEqual(up - lo, 1.0 / n + 2.0 / g + 1e-12)
            self.assertTrue(lo <= mu <= up)
            # A mean beyond the confinement is rejected with infinite capital.
            outside = mu + (1.0 - order[-1]) / n + 0.02
            if outside <= 1.0:
                self.assertEqual(wor_log_capital(order, n, outside)[-1], math.inf)

    def test_sets_are_nested_with_running_intersection(self) -> None:
        """Running intersection makes the intervals nested."""
        cs = wor_confidence_sequence(POP6, 6, 0.1, grid_size=60)
        for t in range(1, 6):
            self.assertGreaterEqual(cs.lower[t], cs.lower[t - 1])
            self.assertLessEqual(cs.upper[t], cs.upper[t - 1])


class GrapaBetTests(unittest.TestCase):
    """Appendix B.2 and B.3: the GRAPA bet and its Taylor approximation."""

    X = (0.31, 0.62, 0.18, 0.55, 0.47, 0.71, 0.39)

    def test_grapa_solves_its_estimating_equation(self) -> None:
        """Equation (42): the untruncated GRAPA bet zeroes the score, 1e-12."""
        m_t = 0.4
        lam = grapa_bet(self.X, m_t, c=0.999)
        score = math.fsum((v - m_t) / (1.0 + lam * (v - m_t)) for v in self.X)
        self.assertLess(abs(lam), 0.999 / m_t)
        self.assertLess(abs(score) / len(self.X), 1e-12)

    def test_agrapa_is_one_newton_step_of_the_grapa_equation(self) -> None:
        """B.3 derivation: unregularised aGRAPA = g(0) / (-g'(0)) exactly."""
        for m_t in (0.25, 0.4, 0.5):
            g0 = _mean(tuple(v - m_t for v in self.X))
            slope = _mean(tuple((v - m_t) ** 2 for v in self.X))
            newton = g0 / slope
            got = agrapa_bet(self.X, m_t, c=0.999, regularised=False)
            self.assertLess(-0.999 / (1.0 - m_t), newton)
            self.assertLess(newton, 0.999 / m_t)
            self.assertAlmostEqual(got, newton, delta=REL * max(1.0, abs(newton)))

    def test_both_vanish_when_the_sample_mean_equals_m(self) -> None:
        """Both bets are zero at m equal to the sample mean."""
        m_t = _mean(self.X)
        self.assertAlmostEqual(grapa_bet(self.X, m_t), 0.0, delta=1e-12)
        self.assertAlmostEqual(
            agrapa_bet(self.X, m_t, regularised=False), 0.0, delta=1e-12
        )

    def test_bets_agree_to_second_order_near_the_sample_mean(self) -> None:
        """The relative gap is O(delta^2) for symmetric data (Taylor of B.3)."""
        spread = (-0.2, -0.1, 0.0, 0.1, 0.2, -0.15, 0.15, -0.05, 0.05)
        gaps = []
        for delta in (0.03, 0.015, 0.0075):
            data = tuple(0.5 + delta + s for s in spread)
            m_t = 0.5
            a = agrapa_bet(data, m_t, c=0.99, regularised=False)
            g = grapa_bet(data, m_t, c=0.99)
            gaps.append(abs(g - a) / abs(a))
        self.assertLess(gaps[1] / gaps[0], 0.35)
        self.assertLess(gaps[2] / gaps[1], 0.35)
        self.assertLess(gaps[2], 1e-2)

    def test_truncation_and_empty_history(self) -> None:
        """Bets are clipped to [-c/(1-m), c/m]; no history means no bet."""
        data = (0.99,) * 6
        self.assertEqual(grapa_bet(data, 0.1, c=0.5), 0.5 / 0.1)
        self.assertAlmostEqual(grapa_bet((0.01,) * 6, 0.9, c=0.5), -5.0, delta=1e-12)
        self.assertAlmostEqual(
            agrapa_bet(data, 0.9, c=0.5, regularised=False), 0.5 / 0.9, delta=1e-15
        )
        self.assertAlmostEqual(
            agrapa_bet(data, 0.1, c=0.5, regularised=False), 1.0 / 0.89, delta=1e-12
        )
        self.assertEqual(grapa_bet((), 0.4), 0.0)
        self.assertEqual(agrapa_bet((), 0.4, regularised=False), 0.0)

    def test_regularised_agrapa_starts_from_the_prior_moments(self) -> None:
        """With no draws mu_hat = 1/2 and sigma2_hat = 1/4 (equation (26))."""
        m_t = 0.3
        expected = (0.5 - m_t) / (0.25 + (0.5 - m_t) ** 2)
        self.assertAlmostEqual(agrapa_bet((), m_t, c=0.99), expected, delta=1e-15)

    def test_predictable(self) -> None:
        """The bet at time t does not change when later draws change."""
        base = wor_bets(self.X, 20, 0.45)
        changed = wor_bets((*self.X[:4], 0.0, 1.0, 0.5), 20, 0.45)
        for a, b in zip(base[:5], changed[:5], strict=True):
            self.assertEqual(a, b)
        self.assertNotEqual(base[5], changed[5])
        base_g = wor_bets(self.X, 20, 0.45, strategy="grapa")
        changed_g = wor_bets((*self.X[:4], 0.0, 1.0, 0.5), 20, 0.45, strategy="grapa")
        self.assertEqual(base_g[:5], changed_g[:5])

    def test_wor_bets_use_m_t_not_m(self) -> None:
        """Remark 4: the bet at step 3 is the bet against m_3 of equation (33)."""
        x = (0.3, 0.8, 0.5, 0.6)
        n_pop, m = 10, 0.5
        m_3 = wor_conditional_mean(m, math.fsum(x[:2]), 3, n_pop)
        bets = wor_bets(x, n_pop, m, strategy="grapa", c=0.75)
        self.assertEqual(bets[2], grapa_bet(x[:2], m_3, 0.75))
        bets_a = wor_bets(x, n_pop, m, c=0.75)
        self.assertEqual(bets_a[2], agrapa_bet(x[:2], m_3, 0.75))


class LargePopulationLimitTests(unittest.TestCase):
    """As N grows the without-replacement process tends to the i.i.d. one."""

    def test_hedged_capital_approaches_the_with_replacement_process(self) -> None:
        """m_t -> m: log capital within 1e-4 of hedged_capital_log_process."""
        rng = random.Random(20261203)
        x = [rng.random() for _ in range(12)]
        for m in (0.3, 0.5, 0.65):
            wor = wor_hedged_log_capital(x, 10**8, m, 0.05)
            iid = hedged_capital_log_process(x, m, 0.05)
            for a, b in zip(wor, iid, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-5)

    def test_hedged_bets_equal_the_with_replacement_bets(self) -> None:
        """The plug-in bets of page 21 are those of equation (26), exactly."""
        rng = random.Random(7)
        x = [rng.random() for _ in range(9)]
        wor = wor_hedged_confidence_sequence(x, 50, 0.05, grid_size=10)
        iid = hedged_capital_confidence_sequence(x, 0.05, grid_size=10)
        self.assertEqual(wor.bets, iid.bets)

    def test_interval_approaches_the_with_replacement_interval(self) -> None:
        """Huge N: the confidence sequences agree within two grid cells."""
        rng = random.Random(11)
        x = [min(1.0, max(0.0, rng.gauss(0.4, 0.15))) for _ in range(25)]
        wor = wor_hedged_confidence_sequence(x, 10**8, 0.05, grid_size=200)
        iid = hedged_capital_confidence_sequence(x, 0.05, grid_size=200)
        for a, b in zip(wor.lower + wor.upper, iid.lower + iid.upper, strict=True):
            self.assertAlmostEqual(a, b, delta=2.0 / 200 + 1e-12)

    def test_without_replacement_is_narrower_late_in_a_small_population(
        self,
    ) -> None:
        """Sampling most of a population gives a tighter interval than i.i.d."""
        rng = random.Random(5)
        pop = [rng.random() for _ in range(40)]
        order = pop[:]
        rng.shuffle(order)
        wor = wor_hedged_confidence_sequence(order, 40, 0.05, grid_size=200)
        iid = hedged_capital_confidence_sequence(order, 0.05, grid_size=200)
        self.assertLess(wor.widths[-1], iid.widths[-1])
        self.assertLessEqual(wor.widths[-1], 1.0 / 40 + 2.0 / 200 + 1e-12)


class CoverageSimulationTests(unittest.TestCase):
    """Seeded simulation as an independent check of the guarantee."""

    def test_hedged_sequence_coverage_in_a_population_of_thirty(self) -> None:
        """Share of random orders whose sequence covers mu is at least 1 - alpha."""
        rng = random.Random(20261203)
        pop = [rng.betavariate(2.0, 5.0) for _ in range(30)]
        mu = _mean(tuple(pop))
        reps, alpha = 300, 0.1
        covered = 0
        for _ in range(reps):
            order = pop[:]
            rng.shuffle(order)
            cs = wor_hedged_confidence_sequence(order[:20], 30, alpha, grid_size=80)
            covered += cs.covers(mu)
        share = covered / reps
        self.assertGreaterEqual(share, 1.0 - alpha - _mcse_bound(alpha, reps))


class ValidationTests(unittest.TestCase):
    """Argument checks."""

    def test_invalid_arguments(self) -> None:
        """Out-of-range inputs raise ValueError."""
        with self.assertRaises(ValueError):
            wor_log_capital([0.5, 1.2], 5, 0.5)
        with self.assertRaises(ValueError):
            wor_log_capital([0.5] * 6, 5, 0.5)
        with self.assertRaises(ValueError):
            wor_log_capital([0.5], 5, 1.5)
        with self.assertRaises(ValueError):
            wor_log_capital([0.5], 5, 0.5, strategy="kelly")
        with self.assertRaises(ValueError):
            wor_log_capital([0.5], 5, 0.5, c=1.0)
        with self.assertRaises(ValueError):
            wor_confidence_sequence([0.5], 5, 0.0)
        with self.assertRaises(ValueError):
            wor_confidence_sequence([0.5], 5, 0.05, grid_size=1)
        with self.assertRaises(ValueError):
            wor_hedged_confidence_sequence([0.5], 5, 0.05, theta=1.0)
        with self.assertRaises(ValueError):
            wor_hedged_confidence_sequence([0.5, 0.5], 5, 0.05, horizon=1)
        with self.assertRaises(ValueError):
            wor_hedged_confidence_sequence([0.5], 5, 0.05, horizon=6)
        with self.assertRaises(ValueError):
            wor_conditional_mean(0.5, 0.0, 6, 5)
        with self.assertRaises(ValueError):
            grapa_bet([0.5], 0.0)
        with self.assertRaises(ValueError):
            agrapa_bet([2.0], 0.5)

    def test_horizon_gives_the_fixed_time_interval(self) -> None:
        """Remark 4 bets use the horizon: the last interval is the CI."""
        cs = wor_hedged_confidence_sequence(POP6[:4], 6, 0.05, grid_size=50, horizon=4)
        self.assertEqual(cs.method, "wor-hedged-ci")
        plain = wor_hedged_confidence_sequence(POP6[:4], 6, 0.05, grid_size=50)
        self.assertNotEqual(cs.bets, plain.bets)


class ProtocolLinkTests(unittest.TestCase):
    """A futility plan and a betting sequence in the protocol fingerprint."""

    LOOKS = [0.25, 0.5, 0.75, 1.0]
    PINNED_JSON = (
        '{"alpha":0.05,"c":0.5,"drift":3.0,"efficacy_boundaries":[4.0,3.0,2.5,2.0],'
        '"futility_boundaries":[-1.9577307373,-0.1345144524,0.9574654272,2.0],'
        '"grid_size":400,"information_fractions":[0.25,0.5,0.75,1.0],'
        '"method":"hedged","population_size":40,"regularised":true,'
        '"schema_version":1,"seed":20261203,"theta":0.5,"threshold":0.2}'
    )
    PINNED_PLAN_DIGEST = (
        "3f94cfb1686328b6e56f02e830421a937d12d350f3c3ef1411b44b6eeb2286d4"
    )
    PINNED_PROTOCOL_DIGEST = (
        "5cba7efff09948abbfaeaeaa0f0c6d16b4ef2eb0012614373d9dbf8b56787e68"
    )

    @classmethod
    def setUpClass(cls) -> None:
        """Build a four-look one-sided plan with a futility boundary.

        References:
            [EQ-MEAS-PLAN-012], [EQ-MEAS-PLAN-044], [EQ-MEAS-PLAN-053].

        """
        base = futility_boundaries(
            cls.LOOKS, alpha=0.025, power=0.9, sides=1, futility_looks=[]
        )
        cls.futility = one_sided_futility_plan(
            base.efficacy_boundaries,
            cls.LOOKS,
            drift=base.drift,
            threshold=0.2,
        )

    def protocol(self) -> ExperimentProtocol:
        """Return a protocol without any declared plan."""
        return ExperimentProtocol(
            name="audit sample",
            factors=(ProtocolFactor("lot", ("a", "b")),),
            response="defect share",
            analysis="betting confidence sequence for the lot mean",
        )

    def plan(self, **changes: object) -> BettingPlan:
        """Return the reference plan with some settings changed."""
        args: dict[str, object] = {
            "population_size": 40,
            "alpha": 0.05,
            "seed": 20261203,
            "method": "hedged",
            "c": 0.5,
            "theta": 0.5,
            "regularised": True,
            "grid_size": 200,
            "futility": self.futility,
        }
        args.update(changes)
        size = args.pop("population_size")
        alpha = args.pop("alpha")
        return betting_plan(size, alpha, **args)  # type: ignore[arg-type]

    def test_fingerprint_is_stable_across_runs(self) -> None:
        """Rebuilding everything gives the same text and fingerprint."""
        a = attach_betting_plan(self.protocol(), self.plan())
        b = attach_betting_plan(self.protocol(), self.plan())
        self.assertEqual(a.analysis, b.analysis)
        self.assertEqual(a.fingerprint(), b.fingerprint())
        self.assertEqual(len(a.fingerprint()), 64)
        self.assertNotEqual(a.fingerprint(), self.protocol().fingerprint())

    def test_every_setting_changes_the_fingerprint(self) -> None:
        """Each input, boundary and the seed moves the protocol fingerprint."""
        base = attach_betting_plan(self.protocol(), self.plan()).fingerprint()
        variants = [
            self.plan(population_size=41),
            self.plan(alpha=0.1),
            self.plan(seed=1),
            self.plan(method="agrapa"),
            self.plan(c=0.75),
            self.plan(theta=0.4),
            self.plan(regularised=False),
            self.plan(grid_size=201),
            self.plan(futility=None),
        ]
        other = one_sided_futility_plan(
            self.futility.efficacy_boundaries,
            self.LOOKS,
            drift=self.futility.drift,
            threshold=0.3,
        )
        variants.append(self.plan(futility=other))
        prints = {
            attach_betting_plan(self.protocol(), v).fingerprint() for v in variants
        }
        self.assertNotIn(base, prints)
        self.assertEqual(len(prints), len(variants))

    def test_round_trip_and_reproduced_boundaries(self) -> None:
        """The declared plan reads back equal; its boundaries reproduce."""
        plan = self.plan()
        attached = attach_betting_plan(self.protocol(), plan)
        self.assertEqual(betting_plan_of(attached), plan)
        self.assertTrue(plan.reproduces_boundaries())
        self.assertEqual(plan.futility_boundaries[-1], plan.efficacy_boundaries[-1])
        for got, want in zip(
            plan.futility_boundaries,
            self.futility.futility_boundaries,
            strict=True,
        ):
            self.assertAlmostEqual(got, want, delta=1e-9)

    def test_tampered_boundaries_are_refused(self) -> None:
        """A futility boundary that does not follow from the drift fails."""
        plan = self.plan()
        bad = list(plan.futility_boundaries)
        bad[0] += 0.01
        with self.assertRaises(ValueError):
            BettingPlan(
                plan.population_size,
                plan.alpha,
                plan.method,
                plan.c,
                plan.theta,
                plan.regularised,
                plan.grid_size,
                plan.seed,
                plan.information_fractions,
                plan.efficacy_boundaries,
                tuple(bad),
                plan.threshold,
                plan.drift,
            )
        with self.assertRaises(ValueError):
            BettingPlan(
                40, 0.05, "hedged", 0.5, 0.5, True, 200, 3, (0.5, 1.0), (2.0, 2.0)
            )

    def test_text_that_is_not_canonical_is_refused(self) -> None:
        """Reading rejects a missing, malformed or reformatted record."""
        base = self.protocol()
        with self.assertRaises(ValueError):
            betting_plan_of(base)
        attached = attach_betting_plan(base, self.plan())
        spaced = attached.analysis.replace('"alpha":0.05', '"alpha": 0.05')
        for text in (
            spaced,
            "z\nBetting plan: {not json",
            attached.analysis + "\nBetting plan: {}",
        ):
            broken = ExperimentProtocol(
                name=base.name,
                factors=base.factors,
                response=base.response,
                analysis=text,
            )
            with self.assertRaises(ValueError):
                betting_plan_of(broken)
        with self.assertRaises(ValueError):
            attach_betting_plan(attached, self.plan())

    def test_works_beside_a_two_sided_sequential_plan(self) -> None:
        """Either attachment order gives one text and both plans read back."""
        seq = sequential_plan(self.LOOKS, alpha=0.05)
        bet = self.plan()
        one = attach_sequential_plan(attach_betting_plan(self.protocol(), bet), seq)
        two = attach_betting_plan(attach_sequential_plan(self.protocol(), seq), bet)
        self.assertEqual(one.analysis, two.analysis)
        self.assertEqual(one.fingerprint(), two.fingerprint())
        self.assertEqual(betting_plan_of(two), bet)
        self.assertEqual(sequential_plan_of(two), seq)

    def test_sampling_order_is_a_seeded_permutation(self) -> None:
        """The order is a permutation, repeatable, and depends on the seed."""
        plan = self.plan()
        order = plan.sampling_order()
        self.assertEqual(sorted(order), list(range(40)))
        self.assertEqual(order, self.plan().sampling_order())
        self.assertNotEqual(order, self.plan(seed=1).sampling_order())
        with self.assertRaises(TypeError):
            self.plan(seed=1.5)
        with self.assertRaises(ValueError):
            self.plan(seed=-1)

    def test_running_the_declared_plan_is_reproducible(self) -> None:
        """The same plan and population give one sequence, equal to a direct call."""
        rng = random.Random(3)
        pop = tuple(rng.random() for _ in range(40))
        plan = self.plan(grid_size=60)
        first = run_betting_plan(plan, pop, draws=15)
        again = run_betting_plan(plan, pop, draws=15)
        self.assertEqual(first, again)
        seen = [pop[i] for i in plan.sampling_order()[:15]]
        direct = wor_hedged_confidence_sequence(seen, 40, 0.05, grid_size=60)
        self.assertEqual(first, direct)
        agrapa = run_betting_plan(
            self.plan(method="agrapa", grid_size=60), pop, draws=15
        )
        self.assertEqual(
            agrapa,
            wor_confidence_sequence(seen, 40, 0.05, c=0.5, grid_size=60),
        )
        self.assertTrue(first.covers(_mean(pop)))
        with self.assertRaises(ValueError):
            run_betting_plan(plan, pop[:-1])
        with self.assertRaises(ValueError):
            run_betting_plan(plan, pop, draws=41)

    def test_pinned_record_and_digest_of_a_fixed_plan(self) -> None:
        """A plan with fixed boundaries keeps its stored JSON and digests.

        The boundaries are the closed form of the conditional-power rule
        (-1.9577307373, -0.1345144524, 0.9574654272, 2) at looks 1/4 to 1
        with final critical value 2, drift 3 and threshold 0.2; the digests
        were stored from a first run and only guard against drift.
        """
        fixed = one_sided_futility_plan(
            [4.0, 3.0, 2.5, 2.0], self.LOOKS, drift=3.0, threshold=0.2
        )
        plan = betting_plan(40, 0.05, seed=20261203, futility=fixed)
        self.assertEqual(plan.canonical_json(), self.PINNED_JSON)
        self.assertEqual(
            plan.fingerprint(), hashlib.sha256(self.PINNED_JSON.encode()).hexdigest()
        )
        self.assertEqual(plan.fingerprint(), self.PINNED_PLAN_DIGEST)
        attached = attach_betting_plan(self.protocol(), plan)
        self.assertEqual(attached.fingerprint(), self.PINNED_PROTOCOL_DIGEST)
        z = NormalDist().inv_cdf(0.8)
        first = (2.0 - 3.0 * 0.75 - z * math.sqrt(0.75)) / math.sqrt(0.25)
        self.assertAlmostEqual(plan.futility_boundaries[0], first, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
