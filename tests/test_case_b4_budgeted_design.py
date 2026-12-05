"""Tests of integrated case B4 (uncertainty-aware design under a budget).

The expected values come from routes that do not use the study code: closed
forms of the linear Gaussian problem written out here with ``math.erf``,
order statistics of the drawn batch, a brute-force grid search written here,
and an integration of the density. The last group checks the stored result
file (digests, closed forms, one rerun cell) and runs a reduced study.

References:
    [EQ-OPT-SAA-001], [EQ-RISK-CVAR-001], [EQ-REL-ROBUST-002],
    [EQ-REL-CHANCE-NORMAL-001], [EQ-MEAS-PLAN-031].

"""

from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path
from statistics import NormalDist

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import case_b4_budgeted_design as b4  # noqa: E402

RESULT = ROOT / "benchmarks" / "results" / "case_b4_budgeted_design.json"
PHI = NormalDist()
A = b4.LinearGaussianCase()
S = b4.QuadraticLoadCase()


def _pdf(z: float) -> float:
    """Return the standard normal density.

    References:
        No mathematical equation is evaluated.

    """
    return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)


def _mean_loss_a(x: float) -> float:
    """Return ``E L`` of problem A, written independently with erf.

    References:
        [EQ-OPT-SAA-001].

    """
    zk = (A.kappa * x - A.delta) / A.sigma
    upper = 0.5 * math.erfc(zk / math.sqrt(2.0))
    return A.cost * x + A.penalty * A.sigma * (_pdf(zk) - zk * upper)


def _batch(case: b4.Case, n: int, replicate: int = 0, partition: str = "optimization"):
    """Return a scenario batch of the study provider.

    References:
        No mathematical equation is evaluated.

    """
    return b4.make_provider(case).draw(n, partition=partition, replicate=replicate)


class ClosedFormTests(unittest.TestCase):
    """The analytic problem A against independent derivations."""

    def test_optima_satisfy_their_first_order_conditions(self) -> None:
        """The derived optima give the failure probabilities r, r(1-a), eps."""
        opt = A.closed_form_optima()
        r = A.cost / (A.penalty * A.kappa)
        fail = {
            k: 0.5 * math.erfc(((A.kappa * v - A.delta) / A.sigma) / math.sqrt(2.0))
            for k, v in opt.items()
        }
        self.assertAlmostEqual(fail["saa_mean"], r, places=12)
        self.assertAlmostEqual(fail["cvar"], r * (1 - b4.ALPHA_CVAR), places=12)
        self.assertAlmostEqual(fail["chance"], b4.EPS_CHANCE, places=12)
        self.assertAlmostEqual(fail["deterministic"], 0.5, places=12)
        self.assertAlmostEqual(opt["deterministic"], A.delta / A.kappa, places=12)

    def test_mean_optimum_by_grid_search_of_an_independent_formula(self) -> None:
        """A grid minimum of the erf formula sits at the closed-form optimum."""
        grid = [i * 0.001 for i in range(0, 12001)]
        best = min(grid, key=_mean_loss_a)
        self.assertAlmostEqual(best, A.closed_form_optima()["saa_mean"], delta=2e-3)

    def test_quadrature_matches_the_closed_forms(self) -> None:
        """Gauss-Legendre in z reproduces the mean and CVaR of problem A."""
        for x in (0.0, 2.5, 5.9, 8.2, 14.0):
            self.assertAlmostEqual(b4.population_mean(A, x), _mean_loss_a(x), places=11)
            self.assertAlmostEqual(
                b4.population_cvar(A, x, 0.9), A.closed_form_cvar(x, 0.9), places=11
            )

    def test_cvar_by_tail_sampling_of_the_quantile_function(self) -> None:
        """CVaR from an equal-mass average of the loss over the upper tail."""
        x, alpha, m = 7.0, 0.9, 20000
        total = 0.0
        for i in range(m):
            u = alpha + (1.0 - alpha) * (i + 0.5) / m
            y = A.delta + A.sigma * PHI.inv_cdf(u) - A.kappa * x
            total += A.cost * x + A.penalty * max(y, 0.0)
        self.assertAlmostEqual(total / m, b4.population_cvar(A, x, alpha), places=3)

    def test_reference_optima_agree_with_closed_forms(self) -> None:
        """Quadrature-and-search references equal the derived optima."""
        exact = A.closed_form_optima()
        for name in ("deterministic", "saa_mean", "cvar", "chance"):
            self.assertAlmostEqual(
                b4.reference_optimum(A, name), exact[name], delta=1e-6, msg=name
            )

    def test_cvar_optimum_equals_chance_optimum_at_matching_level(self) -> None:
        """CVaR_a with cost ratio r is the chance optimum at eps = r (1 - a)."""
        r = A.cost / (A.penalty * A.kappa)
        x_c = (A.delta + A.sigma * PHI.inv_cdf(1 - r * (1 - b4.ALPHA_CVAR))) / A.kappa
        self.assertAlmostEqual(A.closed_form_optima()["cvar"], x_c, places=12)

    def test_student_five_survival_matches_the_density(self) -> None:
        """The closed-form t5 tail equals an integral of its density."""
        for t in (0.0, 1.0, 2.5):
            tail = b4.integrate(b4._student5_pdf, t, 400.0, panels=40000)
            self.assertAlmostEqual(b4._student5_sf(t), tail, places=5)
        self.assertAlmostEqual(b4._student5_sf(0.0), 0.5, places=14)

    def test_total_variation_of_a_law_with_itself_is_zero(self) -> None:
        """The distance of a law from itself vanishes; alternatives are positive."""
        laws = A.laws()
        self.assertAlmostEqual(b4.total_variation(A, laws[0]), 0.0, places=12)
        for law in laws[1:]:
            self.assertGreater(b4.total_variation(A, law), 0.05)


class SolverTests(unittest.TestCase):
    """The scenario solves against order statistics and brute force."""

    def setUp(self) -> None:
        """Draw the 200-scenario design batch.

        References:
            No mathematical equation is evaluated.

        """
        self.n = 200
        self.batch = _batch(A, self.n)
        self.xi = sorted(self.batch.values)

    def test_saa_mean_is_an_order_statistic(self) -> None:
        """The SAA mean optimum is the quantile with 33 scenarios above it."""
        r = A.cost / (A.penalty * A.kappa)
        k = self.n - math.floor(r * self.n)
        expected = (self.xi[k - 1] + A.delta) / A.kappa
        solve = b4.solve_objective(A, "saa_mean", self.batch)
        self.assertAlmostEqual(solve.x, expected, delta=2e-5)

    def test_chance_is_an_order_statistic(self) -> None:
        """At most four of 200 scenarios may fail: the 196th order statistic."""
        k = self.n - math.floor(b4.EPS_CHANCE * self.n)
        expected = (self.xi[k - 1] + A.delta) / A.kappa
        solve = b4.solve_objective(A, "chance", self.batch)
        self.assertAlmostEqual(solve.x, expected, delta=2e-6)
        failures = sum(1 for v in self.xi if A.delta + v - A.kappa * solve.x > 0)
        self.assertEqual(failures, 4)

    def test_cvar_matches_a_brute_force_grid(self) -> None:
        """The searched CVaR value is within 1e-6 of the best grid value."""

        def cvar(x: float) -> float:
            losses = sorted(
                A.cost * x + A.penalty * max(A.delta + v - A.kappa * x, 0.0)
                for v in self.xi
            )
            tail = int(round((1 - b4.ALPHA_CVAR) * self.n))
            return math.fsum(losses[-tail:]) / tail

        solve = b4.solve_objective(A, "cvar", self.batch)
        grid = min(cvar(i * 0.005) for i in range(0, 4001))
        self.assertLessEqual(cvar(solve.x), grid + 1e-6)
        self.assertLessEqual(grid, cvar(solve.x) + 1e-2)

    def test_deterministic_sits_at_the_kink(self) -> None:
        """The baseline is x = delta / kappa with one model call per evaluation."""
        solve = b4.solve_objective(A, "deterministic", self.batch)
        self.assertAlmostEqual(solve.x, A.delta / A.kappa, delta=1e-5)
        self.assertEqual(solve.model_calls, solve.evaluations)

    def test_robust_box_and_gaussian_plugin(self) -> None:
        """The box needs no model call; the plug-in follows its own formula."""
        rob = b4.solve_objective(A, "robust_box", self.batch)
        self.assertEqual(rob.model_calls, 0)
        self.assertAlmostEqual(rob.x, (A.delta + 2.0 * A.sigma) / A.kappa, delta=1e-5)
        mean = math.fsum(self.xi) / self.n
        var = math.fsum((v - mean) ** 2 for v in self.xi) / (self.n - 1)
        expected = (
            mean + PHI.inv_cdf(1 - b4.EPS_CHANCE) * math.sqrt(var) + A.delta
        ) / A.kappa
        plug = b4.solve_objective(A, "gauss_plugin", self.batch)
        self.assertAlmostEqual(plug.x, expected, delta=1e-5)
        self.assertEqual(plug.model_calls, self.n)

    def test_model_call_counts(self) -> None:
        """Every scenario evaluation is one model call (evaluations x N)."""
        for objective in ("saa_mean", "cvar", "chance"):
            s = b4.solve_objective(A, objective, self.batch)
            self.assertEqual(s.model_calls, s.evaluations * self.n, objective)

    def test_batches_are_reproducible_and_partitions_differ(self) -> None:
        """Same ids and digest on a redraw; holdout shares no value."""
        again = _batch(A, self.n)
        self.assertEqual(again.digest(), self.batch.digest())
        self.assertEqual(again.sample_ids, tuple(range(self.n)))
        hold = _batch(A, self.n, partition="holdout")
        self.assertNotEqual(hold.digest(), self.batch.digest())
        self.assertFalse(set(hold.values) & set(self.batch.values))

    def test_a_wrong_direction_chance_search_would_be_caught(self) -> None:
        """A chance design that ignores the budget would not give four failures."""
        x_too_small = (self.xi[self.n // 2] + A.delta) / A.kappa
        failures = sum(1 for v in self.xi if A.delta + v - A.kappa * x_too_small > 0)
        self.assertGreater(failures, 4)


class NonlinearModelTests(unittest.TestCase):
    """The Newton-solved model of problem S."""

    def test_newton_agrees_with_the_closed_form_and_counts_iterations(self) -> None:
        """Margin from Newton equals the quadratic formula; iterations > calls."""
        counter = b4.ModelCounter()
        model = S.model(counter)
        for x, q in ((0.0, 20.0), (1.0, 40.0), (3.0, 90.0)):
            a = S.h0 + x
            theta = (-a + math.sqrt(a * a + 4 * S.beta * q)) / (2 * S.beta)
            self.assertAlmostEqual(model(x, q) + S.theta_limit, theta, places=9)
            self.assertAlmostEqual(S.theta_exact(x, q), theta, places=9)
        self.assertEqual(counter.calls, 3)
        self.assertGreater(counter.iterations, counter.calls)

    def test_reference_optima_have_the_stated_failure_levels(self) -> None:
        """Deterministic 1/2, chance eps; the references are interior."""
        det = b4.reference_optimum(S, "deterministic")
        cc = b4.reference_optimum(S, "chance")
        self.assertAlmostEqual(b4.failure_probability(S, det), 0.5, places=9)
        self.assertAlmostEqual(b4.failure_probability(S, cc), b4.EPS_CHANCE, places=9)
        for name in ("saa_mean", "cvar"):
            x = b4.reference_optimum(S, name)
            self.assertTrue(0.01 < x < S.x_max - 0.01)

    def test_reference_mean_is_a_minimum(self) -> None:
        """The population mean is larger on both sides of its reference."""
        x = b4.reference_optimum(S, "saa_mean")
        f = b4.population_mean(S, x)
        self.assertGreater(b4.population_mean(S, x - 0.05), f)
        self.assertGreater(b4.population_mean(S, x + 0.05), f)

    def test_saa_mean_on_the_simulator_is_close_to_the_reference(self) -> None:
        """A 800-scenario solve lands within a loose, stated band of the reference."""
        x = b4.reference_optimum(S, "saa_mean")
        s = b4.solve_objective(S, "saa_mean", _batch(S, 800))
        self.assertLess(abs(s.x - x), 0.35)
        self.assertGreater(s.iterations, s.model_calls)


class AdaptiveAndHoldoutTests(unittest.TestCase):
    """Verification effort and the independent holdout."""

    def test_fixed_plan_sizes(self) -> None:
        """Hoeffding plan and zero-failure size from their closed forms."""
        self.assertEqual(b4.hoeffding_plan(0.03), math.ceil(math.log(40.0) / 0.0018))
        self.assertEqual(b4.hoeffding_plan(0.03), 2050)
        n = math.ceil(math.log(0.05) / math.log(0.98))
        self.assertEqual(n, 149)

    def test_confidence_sequence_is_cheaper_for_rare_failures(self) -> None:
        """For p near 0.017 the sequence stops far below the fixed plan."""
        x = A.closed_form_optima()["cvar"]
        rows = b4.adaptive_study(A, {"cvar": x}, (0.03,), 3, 200, 6000, 20)
        row = rows[0]
        self.assertLess(row["cs_cost_ratio_vs_fixed"], 0.5)
        self.assertTrue(row["cost_advantage"].startswith("sequential cheaper"))
        self.assertEqual(row["cs_target_met_share"], 1.0)

    def test_advantage_disappears_for_a_balanced_failure_probability(self) -> None:
        """For p = 1/2 the sequence needs more draws than the fixed plan."""
        x = A.closed_form_optima()["deterministic"]
        rows = b4.adaptive_study(A, {"det": x}, (0.05,), 2, 200, 8000, 20)
        row = rows[0]
        self.assertGreater(row["cs_cost_ratio_vs_fixed"], 1.0)
        self.assertTrue(row["cost_advantage"].startswith("advantage disappears"))
        self.assertIn("not valid", row["note"])

    def test_holdout_bound_and_paired_error(self) -> None:
        """CP bound exceeds the rate; pairing shrinks the standard error."""
        designs = {"det": 4.0, "mean": 5.93}
        out = b4.holdout_check(A, designs, 1500)
        for entry in out["designs"].values():
            self.assertGreaterEqual(entry["cp_upper_95"], entry["failure_rate"])
        pair = out["pairs"][0]
        self.assertLess(pair["se_paired"], pair["se_unpaired"])
        self.assertEqual(out["zero_failure_sample_size_eps"], 149)
        self.assertEqual(out["model_calls"], 2 * 1500)

    def test_ambiguity_radius_zero_gives_the_mean_design(self) -> None:
        """A zero radius reduces both worst-case objectives to the SAA mean."""
        batch = _batch(A, 100)
        mean = b4.solve_objective(A, "saa_mean", batch).x
        tv = b4.solve_objective(A, "dro", batch, dro=("tv", 0.0)).x
        kl = b4.solve_objective(A, "dro", batch, dro=("kl", 0.0)).x
        self.assertAlmostEqual(tv, mean, delta=1e-5)
        self.assertAlmostEqual(kl, mean, delta=1e-5)

    def test_larger_tv_radius_gives_a_more_cautious_design(self) -> None:
        """The decision does not decrease with the radius."""
        batch = _batch(A, 100)
        xs = [
            b4.solve_objective(A, "dro", batch, dro=("tv", rho)).x
            for rho in (0.0, 0.1, 0.3)
        ]
        self.assertLessEqual(xs[0], xs[1] + 1e-6)
        self.assertLessEqual(xs[1], xs[2] + 1e-6)
        self.assertGreater(xs[2], xs[0] + 0.1)


class StoredResultTests(unittest.TestCase):
    """The stored report and a reduced study."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored report.

        References:
            No mathematical equation is evaluated.

        """
        cls.report = json.loads(RESULT.read_text(encoding="utf-8"))

    def test_schema_and_required_sections(self) -> None:
        """The report carries every section the case format asks for."""
        r = self.report
        self.assertEqual(r["schema_version"], 1)
        for key in (
            "problem_definition",
            "units",
            "assumptions",
            "derivative_provider",
            "backend",
            "optimizer_settings",
            "model_version",
            "seed_lineage",
            "budgets",
            "failure_handling",
            "objective_history",
            "residual_evidence",
            "validation_plan",
            "unresolved_findings",
            "command",
            "design_replicates",
            "adaptive_effort",
            "objective_labels",
        ):
            self.assertIn(key, r)

    def test_stored_closed_forms_and_digests(self) -> None:
        """Closed forms and scenario digests are recomputed, not trusted."""
        r = self.report
        exact = A.closed_form_optima()
        for name, value in r["populations"]["A"]["reference_decisions"].items():
            self.assertAlmostEqual(value, exact[name], places=12)
        for key, digest in r["scenario_digests"].items():
            case_name, partition, replicate, n = key.split(":")
            case = A if case_name == "A" else S
            batch = _batch(case, int(n), int(replicate), partition)
            self.assertEqual(batch.digest(), digest, key)
        self.assertLess(
            max(abs(v) for v in r["exact_checks_A"]["difference"].values()), 1e-6
        )

    def test_stored_replicate_is_reproduced(self) -> None:
        """Rerun replicate 0 of the stored SAA-mean cell at 50 scenarios."""
        row = next(
            x
            for x in self.report["design_replicates"]
            if x["case"] == "A"
            and x["n_scenarios"] == 50
            and x["objective"] == "saa_mean"
        )
        s = b4.solve_objective(A, "saa_mean", _batch(A, 50, 0))
        self.assertAlmostEqual(s.x, row["decisions"][0], delta=1e-4)

    def test_stored_findings_hold(self) -> None:
        """Stated findings follow from the stored numbers."""
        rows = self.report["design_replicates"]

        def cell(case: str, n: int, objective: str) -> dict:
            return next(
                x
                for x in rows
                if x["case"] == case
                and x["n_scenarios"] == n
                and x["objective"] == objective
            )

        big = max(x["n_scenarios"] for x in rows)
        small = min(x["n_scenarios"] for x in rows)
        # the spread of the decision shrinks with the scenario count
        for obj in ("saa_mean", "cvar", "chance"):
            self.assertLess(
                cell("A", big, obj)["decision"]["sd"],
                cell("A", small, obj)["decision"]["sd"],
            )
        # same search, same evaluations: the SAA solve costs N times the baseline
        self.assertEqual(
            cell("A", big, "deterministic")["model_calls_per_solve"]["mean"] * big,
            cell("A", big, "saa_mean")["model_calls_per_solve"]["mean"],
        )
        # the deterministic baseline fails half of the time
        self.assertAlmostEqual(
            cell("A", big, "deterministic")["failure_probability"]["mean"],
            0.5,
            delta=1e-4,
        )

    def test_reduced_study_runs_and_is_consistent(self) -> None:
        """A small end-to-end run reproduces the structure of the report."""
        rep = b4.run_study(
            sizes=(40,),
            replicates=2,
            n_holdout=300,
            adaptive_replicates=1,
            naive_replicates=5,
            adaptive_half_widths=(0.08,),
            adaptive_max=3000,
            include_case_s=False,
            command="test",
        )
        self.assertEqual(rep["schema_version"], 1)
        self.assertEqual(len(rep["design_replicates"]), 6)
        self.assertEqual(len(rep["adaptive_effort"]), 4)
        fail = rep["cases"]["A"]["law_sensitivity"]["laws"]
        for name, p in fail["scale_x1.25"]["failure_probability"].items():
            self.assertGreater(p, fail["assumed"]["failure_probability"][name] - 1e-12)


if __name__ == "__main__":
    unittest.main()
