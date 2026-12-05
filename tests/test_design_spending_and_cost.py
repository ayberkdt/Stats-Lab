"""Tests for alpha spending, simulated cluster power, cost curves and reports.

Expected values are analytic: the spent alpha equals the spending function at
every look to quadrature tolerance, the total equals the target, the cost
optimum equals its closed form and an exhaustive integer search. Seeded Monte
Carlo runs are independent checks within a few Monte Carlo standard errors,
never expected values.

References:
    [EQ-MEAS-PLAN-005], [EQ-MEAS-PLAN-008], [EQ-MEAS-PLAN-009],
    [EQ-MEAS-PLAN-010], [EQ-MEAS-PLAN-011], [REF-LAN-DEMETS-1983].

"""

from __future__ import annotations

import json
import math
import random
import unittest
from statistics import NormalDist

from uncertis.measurement.design import (
    PlanningAssumption,
    PlanningResult,
    alpha_spending_boundaries,
    build_planning_report,
    cluster_mean_variance,
    cluster_treatment_power,
    cost_by_replicates,
    cost_precision_frontier,
    group_sequential_boundaries,
    obrien_fleming_spending,
    optimal_cost_allocation,
    optimal_replicates,
    pocock_spending,
    result_from_simulation,
    sequential_crossing_probability,
    simulate_cluster_treatment_power,
    simulate_variance_component_power,
    variance_component_power,
)
from uncertis.stats.distributions import FisherF
from uncertis.stats.inference import t_test_power

N01 = NormalDist()
LOOKS = [0.2, 0.4, 0.6, 0.8, 1.0]


class AlphaSpendingTests(unittest.TestCase):
    """Boundaries solved from the Lan-DeMets spending functions."""

    def test_spending_functions_formulas_and_endpoints(self) -> None:
        """The two functions equal their closed forms and spend alpha at 1."""
        z = N01.inv_cdf(0.975)
        for t in (0.1, 0.37, 0.9):
            self.assertAlmostEqual(
                obrien_fleming_spending(t), 2 - 2 * N01.cdf(z / math.sqrt(t)), 14
            )
            self.assertAlmostEqual(
                pocock_spending(t), 0.05 * math.log(1 + (math.e - 1) * t), 14
            )
        self.assertAlmostEqual(obrien_fleming_spending(1.0), 0.05, 14)
        self.assertAlmostEqual(pocock_spending(1.0), 0.05, 14)

    def test_spent_alpha_equals_function_at_each_look(self) -> None:
        """Recomputed cumulative crossing probability equals a(t_k)."""
        for kind, func in (
            ("obrien-fleming", obrien_fleming_spending),
            ("pocock", pocock_spending),
        ):
            for looks in (LOOKS, [0.3, 0.55, 1.0]):
                design = alpha_spending_boundaries(looks, spending=kind, panels=8)
                for t, target, got in zip(
                    looks,
                    design.cumulative_alpha,
                    design.achieved_cumulative_alpha,
                    strict=True,
                ):
                    self.assertAlmostEqual(target, func(t), 14)
                    self.assertLess(abs(got - func(t)), 1e-9, (kind, t))
                self.assertLess(abs(design.achieved_alpha - 0.05), 1e-9)
                self.assertAlmostEqual(sum(design.incremental_alpha), 0.05, 14)

    def test_first_look_is_the_exact_normal_quantile(self) -> None:
        """At look 1 the boundary is ``z_(1 - a(t_1) / 2)``."""
        for kind, func in (
            ("obrien-fleming", obrien_fleming_spending),
            ("pocock", pocock_spending),
        ):
            design = alpha_spending_boundaries(LOOKS, spending=kind, panels=4)
            expected = N01.inv_cdf(1.0 - func(LOOKS[0]) / 2.0)
            self.assertAlmostEqual(design.boundaries[0], expected, 9)

    def test_equal_spacing_reproduces_the_classical_boundaries(self) -> None:
        """Spending the classical crossing probabilities returns the classics."""
        for kind in ("pocock", "obrien-fleming"):
            classic = group_sequential_boundaries(LOOKS, kind=kind, panels=4)
            cumulative = {
                t: sequential_crossing_probability(
                    classic.boundaries[: k + 1], LOOKS[: k + 1], panels=4
                )
                for k, t in enumerate(LOOKS)
            }
            design = alpha_spending_boundaries(
                LOOKS, spending=cumulative.__getitem__, panels=4
            )
            self.assertEqual(design.kind, "custom")
            for got, want in zip(design.boundaries, classic.boundaries, strict=True):
                self.assertAlmostEqual(got, want, 6)
            self.assertAlmostEqual(design.achieved_alpha, classic.achieved_alpha, 7)

    def test_lan_demets_types_are_close_to_the_classical_boundaries(self) -> None:
        """Same shape as Pocock and O'Brien-Fleming, not equal to them."""
        pocock = group_sequential_boundaries(LOOKS, kind="pocock", panels=4)
        obf = group_sequential_boundaries(LOOKS, kind="obrien-fleming", panels=4)
        lp = alpha_spending_boundaries(LOOKS, spending="pocock", panels=4)
        lo = alpha_spending_boundaries(LOOKS, spending="obrien-fleming", panels=4)
        for got, want in zip(lp.boundaries, pocock.boundaries, strict=True):
            self.assertLess(abs(got - want), 0.03)
        self.assertLess(abs(lo.boundaries[-1] - obf.boundaries[-1]), 0.03)
        self.assertTrue(
            all(a > b for a, b in zip(lo.boundaries, lo.boundaries[1:], strict=False))
        )
        # The O'Brien-Fleming type spends very little early.
        self.assertLess(lo.incremental_alpha[0], 1e-4)
        self.assertGreater(lp.incremental_alpha[0], 0.01)

    def test_last_look_before_one_spends_the_function_value(self) -> None:
        """Looks ending at 0.7 spend ``a(0.7)``, not the full alpha."""
        design = alpha_spending_boundaries([0.35, 0.7], spending="pocock", panels=8)
        self.assertLess(abs(design.achieved_alpha - pocock_spending(0.7)), 1e-9)

    def test_quadrature_converges(self) -> None:
        """Doubling the panels leaves the boundaries unchanged to 1e-6."""
        coarse = alpha_spending_boundaries(LOOKS, panels=6)
        fine = alpha_spending_boundaries(LOOKS, panels=12)
        for a, b in zip(coarse.boundaries, fine.boundaries, strict=True):
            self.assertAlmostEqual(a, b, 6)

    def test_simulated_type_i_error_matches_the_target(self) -> None:
        """A seeded random-walk simulation gives alpha within four MCSE."""
        design = alpha_spending_boundaries(LOOKS, spending="obrien-fleming", panels=4)
        rng = random.Random(20261202)
        reps, hits = 20000, 0
        for _ in range(reps):
            s, t_prev = 0.0, 0.0
            for t, c in zip(LOOKS, design.boundaries, strict=True):
                s += rng.gauss(0.0, math.sqrt(t - t_prev))
                t_prev = t
                if abs(s) / math.sqrt(t) >= c:
                    hits += 1
                    break
        p = hits / reps
        mcse = math.sqrt(0.05 * 0.95 / reps)
        self.assertLess(abs(p - 0.05), 4 * mcse)

    def test_invalid_inputs_raise(self) -> None:
        """Bad looks, kinds and non-increasing spending raise."""
        with self.assertRaises(ValueError):
            alpha_spending_boundaries([0.5, 0.4, 1.0])
        with self.assertRaises(ValueError):
            alpha_spending_boundaries([0.5, 1.2])
        with self.assertRaises(ValueError):
            alpha_spending_boundaries([0.5, 1.0], spending="unknown")
        with self.assertRaises(ValueError):
            alpha_spending_boundaries([0.5, 1.0], spending=lambda t: 0.05)
        with self.assertRaises(ValueError):
            obrien_fleming_spending(0.0)


class ClusterPowerTests(unittest.TestCase):
    """Analytic and simulated power of balanced random-intercept designs."""

    def test_treatment_power_is_the_cluster_mean_t_power(self) -> None:
        """Power equals the noncentral-t power at ``d = effect / sd(mean)``."""
        got = cluster_treatment_power(10, 5, 1.0, 1.0, 1.5)
        d = 1.5 / math.sqrt(1.0 + 1.0 / 5)
        self.assertAlmostEqual(got, t_test_power(d, 10, design="two-sample"), 12)
        zero = cluster_treatment_power(10, 5, 1.0, 1.0, 0.0)
        self.assertAlmostEqual(zero, 0.05, 9)

    def test_no_between_variance_reduces_to_the_independent_case(self) -> None:
        """With ``sigma_b = 0`` only the cluster means' noise remains."""
        got = cluster_treatment_power(8, 4, 0.0, 2.0, 1.0)
        self.assertAlmostEqual(got, t_test_power(1.0 / 1.0, 8, design="two-sample"), 12)

    def test_variance_component_power_matches_the_scaled_f_tail(self) -> None:
        """Power is a central F tail at the critical value over ``1 + m rho``."""
        g, m, sb, sw = 10, 5, 0.5, 1.0
        dist = FisherF(g - 1, g * (m - 1))
        critical = dist.quantile(0.95)
        expected = dist.sf(critical / (1 + m * sb**2 / sw**2))
        self.assertAlmostEqual(variance_component_power(g, m, sb, sw), expected, 12)
        self.assertAlmostEqual(variance_component_power(g, m, 0.0, sw), 0.05, 12)
        self.assertGreater(
            variance_component_power(g, m + 3, sb, sw),
            variance_component_power(g, m, sb, sw),
        )

    def test_simulated_treatment_power_agrees_within_mcse(self) -> None:
        """A seeded simulation lies within four MCSE of the analytic power."""
        exact = cluster_treatment_power(10, 5, 1.0, 1.0, 1.5)
        sim = simulate_cluster_treatment_power(
            10, 5, 1.0, 1.0, 1.5, replications=4000, seed=7
        )
        self.assertEqual(sim.failures, 0)
        self.assertEqual(sim.replications, 4000)
        self.assertLess(abs(sim.power - exact), 4 * sim.mcse)
        self.assertLess(sim.interval[0], sim.power)
        self.assertGreater(sim.interval[1], sim.power)

    def test_simulated_false_positive_rate_is_near_alpha(self) -> None:
        """With no effect the rejection rate is alpha within four MCSE."""
        sim = simulate_cluster_treatment_power(
            10, 5, 1.0, 1.0, 0.0, replications=4000, seed=11
        )
        self.assertLess(abs(sim.power - 0.05), 4 * math.sqrt(0.05 * 0.95 / 4000))

    def test_simulated_variance_component_power_agrees_within_mcse(self) -> None:
        """The F-test simulation agrees with the exact power, seeded."""
        exact = variance_component_power(10, 5, 0.5, 1.0)
        sim = simulate_variance_component_power(
            10, 5, 0.5, 1.0, replications=4000, seed=3
        )
        self.assertLess(abs(sim.power - exact), 4 * sim.mcse)
        null = simulate_variance_component_power(
            10, 5, 0.0, 1.0, replications=4000, seed=5
        )
        self.assertLess(abs(null.power - 0.05), 4 * math.sqrt(0.05 * 0.95 / 4000))

    def test_mcse_is_the_binomial_standard_error(self) -> None:
        """``mcse = sqrt(p (1 - p) / R)`` and the rate is rejections over R."""
        sim = simulate_cluster_treatment_power(
            6, 3, 1.0, 1.0, 1.0, replications=500, seed=2
        )
        p = sim.rejections / sim.replications
        self.assertEqual(sim.power, p)
        self.assertAlmostEqual(sim.mcse, math.sqrt(p * (1 - p) / 500), 14)

    def test_same_seed_reproduces_and_other_seed_differs(self) -> None:
        """The generator is seeded and local."""
        a = simulate_variance_component_power(5, 3, 1.0, 1.0, replications=300, seed=1)
        b = simulate_variance_component_power(5, 3, 1.0, 1.0, replications=300, seed=1)
        c = simulate_variance_component_power(5, 3, 1.0, 1.0, replications=300, seed=2)
        self.assertEqual(a, b)
        self.assertNotEqual(a.rejections, c.rejections)

    def test_fit_failures_are_counted_apart(self) -> None:
        """A degenerate error scale fails every fit; the rate is not hidden."""
        sim = simulate_variance_component_power(
            4, 3, 0.0, 1e-200, replications=50, seed=1
        )
        self.assertEqual(sim.failures, 50)
        self.assertEqual(sim.power, 0.0)
        self.assertTrue(math.isnan(sim.conditional_power))
        sim_t = simulate_cluster_treatment_power(
            4, 3, 0.0, 1e-200, 0.0, replications=50, seed=1
        )
        self.assertEqual(sim_t.failures, 50)

    def test_invalid_inputs_raise(self) -> None:
        """Domain violations raise ValueError."""
        with self.assertRaises(ValueError):
            cluster_treatment_power(1, 5, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            variance_component_power(5, 1, 1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate_cluster_treatment_power(5, 3, -1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            simulate_variance_component_power(5, 3, 1.0, 1.0, replications=2)


class CostCurveTests(unittest.TestCase):
    """Closed-form and integer cost optima for setups and runs."""

    SB, SW, CS, CR = 1.0, 2.0, 10.0, 1.0

    def test_optimal_replicates_is_the_closed_form(self) -> None:
        """``m* = sqrt(c_s sigma_w^2 / (c_r sigma_b^2))``."""
        m = optimal_replicates(self.SB, self.SW, self.CS, self.CR)
        self.assertAlmostEqual(m, math.sqrt(10 * 4 / 1), 14)

    def test_continuous_cost_is_minimal_and_equals_the_formula(self) -> None:
        """The cost at ``m*`` equals the closed form and beats nearby ``m``."""
        target = 0.3
        v = target**2

        def cost(m: float) -> float:
            """Continuous cost ``a(m) (c_s + c_r m)`` at the variance target."""
            return (self.SB**2 + self.SW**2 / m) / v * (self.CS + self.CR * m)

        opt = optimal_cost_allocation(self.SB, self.SW, self.CS, self.CR, target)
        closed = (self.SB * math.sqrt(self.CS) + self.SW * math.sqrt(self.CR)) ** 2 / v
        self.assertAlmostEqual(opt.continuous_cost, closed, 10)
        self.assertAlmostEqual(cost(opt.continuous_replicates), closed, 10)
        for factor in (0.5, 0.9, 1.1, 2.0):
            self.assertGreater(cost(opt.continuous_replicates * factor), closed)
        self.assertAlmostEqual(
            cluster_mean_variance(
                1, 1, self.SB, self.SW
            ),  # one setup, one run: sb^2 + sw^2
            5.0,
            14,
        )

    def test_integer_optimum_equals_exhaustive_search(self) -> None:
        """The searched design is the cheapest of all integer pairs (a, m)."""
        for target, ub in ((0.3, 0.0), (0.5, 0.2), (0.25, 0.1)):
            opt = optimal_cost_allocation(
                self.SB, self.SW, self.CS, self.CR, target, shared_bias_sd=ub
            )
            best = math.inf
            for m in range(1, 80):
                for a in range(1, 800):
                    var = cluster_mean_variance(
                        a, m, self.SB, self.SW, shared_bias_sd=ub
                    )
                    if var <= target**2 and a * (self.CS + self.CR * m) < best:
                        best = a * (self.CS + self.CR * m)
            self.assertAlmostEqual(opt.best.cost, best, 12)
            self.assertLessEqual(opt.continuous_cost, opt.best.cost + 1e-9)
            self.assertLessEqual(
                math.sqrt(
                    cluster_mean_variance(
                        opt.best.units,
                        opt.best.replicates,
                        self.SB,
                        self.SW,
                        shared_bias_sd=ub,
                    )
                ),
                target + 1e-12,
            )

    def test_curve_over_replicates_reaches_the_target_minimally(self) -> None:
        """Each point meets the target and one fewer setup would not."""
        curve = cost_by_replicates(
            self.SB, self.SW, self.CS, self.CR, 0.3, [1, 2, 4, 8, 16]
        )
        for p in curve:
            self.assertLessEqual(p.standard_deviation, 0.3 + 1e-12)
            if p.units > 1:
                worse = cluster_mean_variance(
                    p.units - 1, p.replicates, self.SB, self.SW
                )
                self.assertGreater(worse, 0.3**2)
            self.assertEqual(p.runs, p.units * p.replicates)
            self.assertAlmostEqual(
                p.cost, p.units * (self.CS + self.CR * p.replicates), 12
            )

    def test_frontier_shows_the_shared_bias_floor(self) -> None:
        """Targets at or below ``u_b`` are infeasible; cost rises as sd falls."""
        frontier = cost_precision_frontier(
            self.SB,
            self.SW,
            self.CS,
            self.CR,
            [0.1, 0.2, 0.25, 0.4, 0.8],
            shared_bias_sd=0.2,
        )
        self.assertEqual(
            [p.feasible for p in frontier], [False, False, True, True, True]
        )
        costs = [p.design.cost for p in frontier if p.design is not None]
        self.assertEqual(costs, sorted(costs, reverse=True))

    def test_no_between_variance_has_no_finite_optimum(self) -> None:
        """With ``sigma_b = 0`` the optimum is not finite and raises."""
        with self.assertRaises(ValueError):
            optimal_replicates(0.0, 1.0, 1.0, 1.0)
        with self.assertRaises(ValueError):
            cost_by_replicates(1.0, 1.0, 1.0, 1.0, 0.2, [1], shared_bias_sd=0.3)


class PlanningReportTests(unittest.TestCase):
    """The planning report records assumptions, results and Monte Carlo error."""

    def make(self, sb: float = 1.0, sw: float = 1.0):
        """Build a report from one simulated power and one analytic value."""
        sim = simulate_cluster_treatment_power(
            6, 3, sb, sw, 1.0, replications=200, seed=4
        )
        return build_planning_report(
            "Cluster design",
            "detect a difference of 1.0 mm",
            [
                PlanningAssumption("sigma_between", 1.0, "mm", "pilot run"),
                PlanningAssumption("alpha", 0.05, "", "two-sided"),
            ],
            [
                result_from_simulation(sim),
                PlanningResult(
                    "power", cluster_treatment_power(6, 3, 1.0, 1.0, 1.0), "analytic"
                ),
            ],
            stop_reason="target not reached; budget exhausted",
        )

    def test_json_round_trip_and_determinism(self) -> None:
        """JSON parses back to the dictionary and repeats exactly."""
        report = self.make()
        text = report.to_json()
        self.assertEqual(json.loads(text), json.loads(json.dumps(report.to_dict())))
        self.assertEqual(text, self.make().to_json())
        data = json.loads(text)
        self.assertEqual(data["results"][0]["replications"], 200)
        self.assertIsNone(data["results"][1]["mcse"])
        self.assertIn("none is computed from observed data", data["prospective_note"])

    def test_markdown_states_assumptions_error_and_stop_reason(self) -> None:
        """Markdown lists the assumptions, MCSE, replications and stop reason."""
        md = self.make().to_markdown()
        for needle in ("sigma_between", "mm", "MCSE", "200", "budget exhausted"):
            self.assertIn(needle, md)

    def test_warnings_for_failures_and_large_mcse(self) -> None:
        """Fit failures and an MCSE above tolerance are flagged."""
        report = self.make(sb=0.0, sw=1e-200)
        self.assertTrue(any("analyses failed" in w for w in report.warnings))
        loose = self.make()
        self.assertTrue(any("exceeds" in w for w in loose.warnings))

    def test_invalid_reports_raise(self) -> None:
        """Empty fields and non-finite values are refused."""
        with self.assertRaises(ValueError):
            build_planning_report("t", "o", [], [], stop_reason="s")
        with self.assertRaises(ValueError):
            build_planning_report(
                "t",
                "o",
                [PlanningAssumption("a", 1.0, "", "r")],
                [PlanningResult("power", math.nan, "analytic")],
                stop_reason="s",
            )


if __name__ == "__main__":
    unittest.main()
