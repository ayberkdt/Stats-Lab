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


def _binomial_cdf(k: int, n: int, p: float) -> float:
    """Return ``P(X <= k)`` for ``X ~ Bin(n, p)`` by a log-space sum.

    References:
        No mathematical equation is evaluated.

    """
    total = 0.0
    for j in range(k + 1):
        log_pmf = (
            math.lgamma(n + 1)
            - math.lgamma(j + 1)
            - math.lgamma(n - j + 1)
            + j * math.log(p)
            + (n - j) * math.log1p(-p)
        )
        total += math.exp(log_pmf)
    return total


def _binomial_upper(k: int, n: int, level: float) -> float:
    """Return the ``p`` with ``P(Bin(n, p) <= k) = level`` by bisection.

    This is the one-sided Clopper-Pearson upper limit, inverted here without
    the library (the default level 0.05 gives confidence 0.95).

    References:
        No mathematical equation is evaluated.

    """
    lo, hi = 1e-12, 1.0 - 1e-12
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if _binomial_cdf(k, n, mid) > level:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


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

    def test_cvar_optimum_by_rockafellar_uryasev_minimisation(self) -> None:
        """Minimising ``t + E[(L - t)^+] / (1 - a)`` over ``t`` then ``x`` agrees.

        The tail-mean derivation is not used: the inner problem is minimised
        over the auxiliary variable ``t`` by golden section and the outer one
        over ``x``, with a Simpson rule written here (kinks make it accurate
        to about 1e-6, so the outer tolerance is 2e-3).
        """
        alpha = b4.ALPHA_CVAR
        count = 6000
        zs = [-8.0 + 16.0 * i / count for i in range(count + 1)]
        weights = [
            (1 if i in (0, count) else 4 if i % 2 else 2) * 16.0 / count / 3.0
            for i in range(count + 1)
        ]

        def ru(x: float) -> float:
            losses = [
                A.cost * x + A.penalty * max(A.delta + A.sigma * z - A.kappa * x, 0.0)
                for z in zs
            ]
            dens = [_pdf(z) * w for z, w in zip(zs, weights, strict=True)]

            def inner(t: float) -> float:
                return t + math.fsum(
                    d * max(v - t, 0.0) for d, v in zip(dens, losses, strict=True)
                ) / (1.0 - alpha)

            best = b4.golden_minimize(inner, 0.0, 30.0, 1e-6)[0]
            return inner(best)

        x_star, _, _ = b4.golden_minimize(ru, 7.0, 9.5, 1e-3)
        self.assertAlmostEqual(x_star, A.closed_form_optima()["cvar"], delta=2e-3)
        self.assertAlmostEqual(
            ru(x_star), A.closed_form_cvar(x_star, alpha), delta=1e-4
        )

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
            self.assertAlmostEqual(
                entry["cp_upper_95"],
                _binomial_upper(entry["failures"], 1500, 0.05),
                delta=1e-9,
            )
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
    """The stored report, the findings quoted from it, and a reduced study."""

    @classmethod
    def setUpClass(cls) -> None:
        """Load the stored report.

        References:
            No mathematical equation is evaluated.

        """
        cls.report = json.loads(RESULT.read_text(encoding="utf-8"))
        cls.studies = cls.report["studies"]

    def _cell(self, case: str, n: int, objective: str) -> dict:  # type: ignore[type-arg]
        """Return one cell of the replicate table.

        References:
            No mathematical equation is evaluated.

        """
        return next(
            x
            for x in self.studies["design_replicates"]
            if x["case"] == case
            and x["n_scenarios"] == n
            and x["objective"] == objective
        )

    def test_schema_and_required_sections(self) -> None:
        """The report carries the top-level keys of the shared case format."""
        r = self.report
        self.assertEqual(r["schema_version"], 1)
        for key in (
            "case",
            "profile",
            "command",
            "problem_definition",
            "units",
            "assumptions",
            "derivative_provider",
            "backend",
            "optimizer_settings",
            "linear_solver_settings",
            "model_and_mesh_version",
            "seed_lineage",
            "budgets",
            "failure_handling",
            "objective_history",
            "kkt_or_residual_evidence",
            "studies",
            "validation_plan",
            "unresolved_findings",
            "timing_seconds",
        ):
            self.assertIn(key, r)
        for key in (
            "design_replicates",
            "adaptive_effort",
            "cases",
            "objective_labels",
        ):
            self.assertIn(key, self.studies)

    def test_stored_closed_forms_and_digests(self) -> None:
        """Closed forms and scenario digests are recomputed, not trusted."""
        r = self.report
        exact = A.closed_form_optima()
        for name, value in self.studies["populations"]["A"][
            "reference_decisions"
        ].items():
            self.assertAlmostEqual(value, exact[name], places=12)
        for key, digest in r["seed_lineage"]["scenario_digests"].items():
            case_name, partition, replicate, n = key.split(":")
            case = A if case_name == "A" else S
            batch = _batch(case, int(n), int(replicate), partition)
            self.assertEqual(batch.digest(), digest, key)
        diffs = self.studies["exact_checks_A"]["difference"].values()
        self.assertLess(max(abs(v) for v in diffs), 1e-6)

    def test_residual_evidence_signs(self) -> None:
        """Left slopes are negative and right slopes positive at the references."""
        for case in ("A", "S"):
            ev = self.report["kkt_or_residual_evidence"][case]
            for name in ("saa_mean", "cvar"):
                self.assertLess(ev[name]["left_slope"], 0.0, (case, name))
                self.assertGreater(ev[name]["right_slope"], 0.0, (case, name))
            self.assertAlmostEqual(ev["chance"]["failure_probability"], 0.02, places=12)
            self.assertAlmostEqual(
                ev["deterministic"]["margin_at_nominal"], 0.0, places=9
            )

    def test_stored_replicate_is_reproduced(self) -> None:
        """Rerun replicate 0 of the stored SAA-mean cell at 50 scenarios.

        A stored decision is the expected value here, so the file is also an
        oracle of this one comparison (registered as such in the oracle
        registry metadata).
        """
        row = self._cell("A", 50, "saa_mean")
        s = b4.solve_objective(A, "saa_mean", _batch(A, 50, 0))
        self.assertAlmostEqual(s.x, row["decisions"][0], delta=1e-4)

    def test_cases_are_independent_and_sizes_are_nested(self) -> None:
        """A and S have their own streams; the 50-batch is a prefix of the 800."""
        za = [v / A.sigma for v in _batch(A, 20).values]
        zs = [
            math.log(v / S.q_log_median) / S.q_log_sigma for v in _batch(S, 20).values
        ]
        self.assertTrue(all(abs(a - b) > 1e-9 for a, b in zip(za, zs, strict=True)))
        digests = self.report["seed_lineage"]["scenario_digests"]
        self.assertNotEqual(
            digests["A:optimization:0:800"], digests["S:optimization:0:800"]
        )
        self.assertEqual(_batch(A, 50).values, _batch(A, 200).values[:50])

    def test_empirical_chance_share_matches_the_exact_binomial(self) -> None:
        """The share of chance designs above eps is P(Bin(N, eps) <= floor(eps N)).

        Derived: the design is the order statistic of the batch with ``k =
        floor(eps N)`` scenarios above it; its true failure probability is a
        beta variable and it exceeds eps exactly when at most ``k`` of ``N``
        scenarios fail, a binomial event. Distribution-free, so it holds for A
        and S. The stored share has 30 replicates; four standard errors.
        """
        for case in ("A", "S"):
            for n in (50, 200, 800):
                k = math.floor(b4.EPS_CHANCE * n)
                theory = _binomial_cdf(k, n, b4.EPS_CHANCE)
                share = self._cell(case, n, "chance")["share_above_eps"]
                se = math.sqrt(theory * (1 - theory) / 30)
                self.assertLess(abs(share - theory), 4 * se, (case, n))
        self.assertAlmostEqual(_binomial_cdf(1, 50, 0.02), 0.7358, places=4)
        self.assertAlmostEqual(_binomial_cdf(16, 800, 0.02), 0.566, places=3)

    def test_findings_quoted_in_the_note_and_the_adr(self) -> None:
        """One assertion per quoted finding, against the stored numbers."""
        big, small = 800, 50
        # A: the deterministic design fails half of the time, the mean design 1/6
        self.assertAlmostEqual(
            self._cell("A", big, "deterministic")["failure_probability"]["mean"],
            0.5,
            places=6,
        )
        self.assertAlmostEqual(
            self._cell("A", big, "saa_mean")["failure_probability"]["mean"],
            1 / 6,
            delta=0.005,
        )
        # A: the chance design is above eps in more than 40 percent of batches
        for n in (50, 200, 800):
            self.assertGreater(self._cell("A", n, "chance")["share_above_eps"], 0.4)
        # A: the plug-in is above one half at 200 and 800, not at 50 (0.53 > 0.5 here)
        shares = [
            self._cell("A", n, "gauss_plugin")["share_above_eps"]
            for n in (50, 200, 800)
        ]
        self.assertTrue(all(0.5 <= x <= 0.61 for x in shares), shares)
        # S: the CVaR share is at least 0.6 at every size, and A's falls to 0.2 at 800
        for n in (50, 200, 800):
            self.assertGreaterEqual(self._cell("S", n, "cvar")["share_above_eps"], 0.6)
        self.assertLessEqual(self._cell("A", big, "cvar")["share_above_eps"], 0.25)
        # S: the population CVaR optimum itself fails with probability above 0.02
        x_cvar = self.studies["populations"]["S"]["reference_decisions"]["cvar"]
        self.assertGreater(b4.failure_probability(S, x_cvar), 0.0216)
        self.assertLess(b4.failure_probability(S, x_cvar), 0.0217)
        # the spread of the mean decision is consistent with 1/sqrt(N): ratio near 4
        for case in ("A", "S"):
            ratio = (
                self._cell(case, small, "saa_mean")["decision"]["sd"]
                / self._cell(case, big, "saa_mean")["decision"]["sd"]
            )
            self.assertTrue(2.5 < ratio < 6.0, (case, ratio))
        # cost: 37 N and 25 N model calls in A
        self.assertEqual(
            self._cell("A", big, "saa_mean")["model_calls_per_solve"]["mean"], 37 * big
        )
        self.assertEqual(
            self._cell("A", big, "chance")["model_calls_per_solve"]["mean"], 25 * big
        )
        # holdout: no Clopper-Pearson bound of a scenario-based design is below 0.02
        holdout = self.studies["cases"]["A"]["holdout"]["designs"]
        for name in ("cvar", "chance", "robust_box", "gauss_plugin"):
            self.assertGreater(holdout[name]["cp_upper_95"], 0.02, name)
        self.assertLess(holdout["cvar"]["exact_failure_probability"], 0.02)
        self.assertGreater(holdout["chance"]["exact_failure_probability"], 0.02)
        # the scale law more than doubles the CVaR design's failure probability
        sens = self.studies["cases"]["A"]["law_sensitivity"]["laws"]
        self.assertGreater(
            sens["scale_x1.25"]["failure_probability"]["cvar"],
            2.0 * sens["assumed"]["failure_probability"]["cvar"],
        )
        # the worst-case-mean design at L1 radius 0.2 fails above 0.1 under scale
        rows = self.studies["cases"]["A"]["ambiguity"]["rows"]
        row = next(x for x in rows if x["kind"] == "tv" and x["radius"] == 0.2)
        self.assertGreater(row["failure_probability"]["scale_x1.25"], 0.1)
        # adaptive effort: cheaper only for the two small probabilities
        for row in self.studies["adaptive_effort"]:
            small_p = row["true_failure_probability"] < 0.05
            self.assertEqual(row["cs_cost_ratio_vs_fixed"] < 1.0, small_p)
            if small_p:
                self.assertLess(row["cs_cost_ratio_vs_fixed"], 0.16)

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
        self.assertEqual(len(rep["studies"]["design_replicates"]), 6)
        self.assertEqual(len(rep["studies"]["adaptive_effort"]), 4)
        fail = rep["studies"]["cases"]["A"]["law_sensitivity"]["laws"]
        for name, p in fail["scale_x1.25"]["failure_probability"].items():
            self.assertGreater(p, fail["assumed"]["failure_probability"][name] - 1e-12)


if __name__ == "__main__":
    unittest.main()
