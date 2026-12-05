"""Fast tests of integrated case B3 (dynamic calibration and sensor design).

The recorded run of ``benchmarks/case_b3_dynamic_calibration.py`` uses 120
independent runs per scenario. Here the exact-discrete identities, the exact
Gaussian benchmark, the constraint, the design cross-checks and one reduced
calibration run are checked against oracles computed in this file (exact
``fractions.Fraction`` arithmetic of the RK4 step matrix, closed forms, an
enumeration), never from the module. Only properties that hold with a large
margin are asserted for the stochastic parts.

References:
    [EQ-INV-REDUCED-001], [EQ-INV-REDUCED-003], [EQ-MEAS-DES-061],
    [EQ-FILT-KF-004].

"""

# ruff: noqa: E501

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import unittest
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks import case_b3_dynamic_calibration as b3  # noqa: E402
from probstat.inverse import Rk4ReducedFunctional, taylor_test  # noqa: E402

RESULT = ROOT / "benchmarks" / "results" / "case_b3_dynamic_calibration.json"
THETA = (Fraction(7, 20), Fraction(4))
H = Fraction(1, 10)


def exact_step_matrix(theta, h):
    """RK4 step matrix of ``x' = A x`` as Fractions: ``sum_{j<=4} (hA)^j / j!``."""
    a, k = theta
    ha = [[Fraction(0), h], [-h * k, -h * a]]

    def mul(p, q):
        return [
            [sum(p[i][m] * q[m][j] for m in range(2)) for j in range(2)]
            for i in range(2)
        ]

    power = [[Fraction(1), Fraction(0)], [Fraction(0), Fraction(1)]]
    total = [row[:] for row in power]
    for j in range(1, 5):
        power = mul(power, ha)
        total = [
            [total[i][c] + power[i][c] / math.factorial(j) for c in range(2)]
            for i in range(2)
        ]
    return total


def exact_positions(theta, h, x0, steps):
    """Positions ``x_1`` after ``0..steps`` steps in exact arithmetic."""
    f = exact_step_matrix(theta, h)
    state = [Fraction(v) for v in x0]
    out = [state[0]]
    for _ in range(steps):
        state = [
            f[0][0] * state[0] + f[0][1] * state[1],
            f[1][0] * state[0] + f[1][1] * state[1],
        ]
        out.append(state[0])
    return out


class ExactDiscreteTests(unittest.TestCase):
    """The discrete model, the Kalman route and the adjoint agree."""

    def test_step_matrix_and_positions_equal_the_fraction_oracle(self):
        """The module's RK4 matrix reproduces the exact polynomial in ``hA``."""
        oracle = exact_positions(THETA, H, (1, 0), 30)
        mine = b3.discrete_positions((0.35, 4.0), b3.MAIN, 30)
        for p, q in zip(oracle, mine, strict=True):
            self.assertLess(abs(float(p) - q), 1e-13)

    def test_misfit_equals_the_fraction_oracle_in_every_route(self):
        """Adjoint value, direct recursion and Kalman log-likelihood share one number."""
        sigma = b3.MAIN.sigma
        positions = exact_positions(THETA, H, (1, 0), 12)
        data = {k: Fraction(k % 5 - 2, 40) + positions[k] for k in range(1, 13)}
        misfit = (
            sum((data[k] - positions[k]) ** 2 for k in data) / 2 / Fraction(sigma) ** 2
        )
        f_data = {k: float(v) for k, v in data.items()}
        functional = b3.make_functional(b3.MAIN, f_data, sigma)
        value = functional.value([0.35, 4.0])
        self.assertLess(abs(value - float(misfit)), 1e-6 * float(misfit))
        self.assertLess(
            abs(b3.discrete_misfit((0.35, 4.0), b3.MAIN, f_data, sigma) - value), 1e-9
        )
        model = b3.kalman_model(b3.MAIN, sigma)
        loglik = model.log_likelihood(
            (0.35, 4.0), b3.kalman_records(b3.MAIN, f_data, 12)
        )
        constant = -0.5 * 12 * math.log(2.0 * math.pi * sigma**2)
        self.assertLess(abs(loglik + value - constant), 1e-9)

    def test_verification_block(self):
        """FD, forward tangent, adjoint and the exact Kalman score coincide."""
        report = b3.verify_exact_discrete()
        self.assertLess(report["log_likelihood_identity_max_gap"], 1e-9)
        gaps = report["gradient_max_relative_gaps"]
        self.assertLess(gaps["adjoint_vs_kalman_score"], 1e-11)
        self.assertLess(gaps["adjoint_vs_forward"], 1e-12)
        self.assertLess(gaps["adjoint_vs_central_difference"], 1e-6)
        self.assertLess(gaps["adjoint_vs_direct_recursion_difference"], 1e-6)
        self.assertLess(
            report["library_information_vs_forward_max_relative_gap"], 1e-10
        )
        self.assertLess(report["rk4_matrix_vs_integrator_max_gap"], 1e-12)
        for outcome in report["taylor_tests"].values():
            self.assertTrue(outcome["passed"])
            self.assertAlmostEqual(outcome["slope"], 2.0, delta=0.1)

    def test_wrong_sign_of_the_parameter_product_fails_the_taylor_test(self):
        """Negative control: flipping ``vjp_theta`` is caught by the Taylor test."""
        setup = b3.MAIN
        base = b3.exact_flow_positions(setup.theta_true, setup, 20)
        data = {k: base[k] + 0.01 * ((-1) ** k) for k in range(1, 21)}

        def flipped(t, x, th, w):
            return [-v for v in b3.vjp_theta(t, x, th, w)]

        wrong = Rk4ReducedFunctional(
            b3.rhs,
            setup.x0,
            step=setup.h,
            steps=20,
            observations={k: [y] for k, y in data.items()},
            observation_map=b3.observe_position,
            observation_weights=[1 / setup.sigma**2],
            vjp_y=b3.vjp_y,
            vjp_theta=flipped,
        )
        result = taylor_test(wrong, [0.4, 3.8], [1.0, 0.0], step=0.02, levels=8)
        self.assertFalse(result.passed)
        good = taylor_test(
            b3.make_functional(setup, data, setup.sigma),
            [0.4, 3.8],
            [1.0, 0.0],
            step=0.02,
            levels=8,
        )
        self.assertTrue(good.passed)

    def test_checkpoint_intervals_give_bitwise_equal_gradients(self):
        """Every checkpoint interval returns the same bits; work grows as stated."""
        report = b3.verify_checkpoints()
        self.assertTrue(report["bitwise_identical_value_and_gradient"])
        rows = report["rows"]
        self.assertEqual(rows[0]["recomputed_steps"], 0)
        recomputed = [r["recomputed_steps"] for r in rows]
        self.assertEqual(recomputed, sorted(recomputed))
        self.assertEqual({r["vjp_evaluations"] for r in rows}, {200})

    def test_model_discrepancy_is_small_against_the_posterior_width(self):
        """Fitting exact-flow data with RK4 biases the parameters far below one sd."""
        report = b3.model_discrepancy()
        self.assertLess(report["max_position_gap_rk4_vs_exact_flow"], 1e-3)
        for z in report["bias_in_sd_units"]:
            self.assertLess(abs(z), 0.05)


class GaussianBenchmarkTests(unittest.TestCase):
    """The unknown initial state has an exact Gaussian posterior."""

    def test_posterior_covariance_equals_the_fraction_normal_equations(self):
        """Kalman, normal equations and the adjoint Hessian match exact Fractions."""
        report = b3.linear_gaussian_benchmark()
        n = report["observations"]
        f = exact_step_matrix(THETA, H)
        sigma2 = Fraction(1, 20) ** 2
        precision = [[Fraction(4), Fraction(0)], [Fraction(0), Fraction(4)]]
        row = [Fraction(1), Fraction(0)]
        for _ in range(n):
            row = [
                row[0] * f[0][0] + row[1] * f[1][0],
                row[0] * f[0][1] + row[1] * f[1][1],
            ]
            for i in range(2):
                for j in range(2):
                    precision[i][j] += row[i] * row[j] / sigma2
        det = precision[0][0] * precision[1][1] - precision[0][1] ** 2
        cov = [
            [precision[1][1] / det, -precision[0][1] / det],
            [-precision[1][0] / det, precision[0][0] / det],
        ]
        mine = report["posterior_covariance_normal_equations"]
        for i in range(2):
            for j in range(2):
                self.assertLess(
                    abs(mine[i][j] - float(cov[i][j])), 1e-9 * abs(float(cov[0][0]))
                )
        self.assertLess(report["kalman_vs_normal_covariance_max_relative_gap"], 1e-9)
        self.assertLess(report["kalman_vs_normal_mean_max_gap"], 1e-10)
        self.assertLess(report["adjoint_hessian_vs_precision_max_relative_gap"], 1e-6)
        self.assertLess(
            report["adjoint_gradient_at_posterior_mean_max_abs"],
            1e-8 * report["adjoint_gradient_scale_at_prior_mean"],
        )


class CalibrationTests(unittest.TestCase):
    """Constrained fit, Laplace approximation and the exact posterior grid."""

    @classmethod
    def setUpClass(cls):
        """Run the reduced main data set once."""
        cls.report = b3.laplace_vs_exact_posterior(b3.MAIN, b3.PROFILES["reduced"])

    def test_fit_is_a_kkt_point_and_agrees_with_the_kalman_score(self):
        """Converged, interior, stationary for the adjoint and for the Kalman score."""
        fit = self.report["fit"]
        self.assertTrue(fit["converged"])
        self.assertTrue(fit["kkt_satisfied"])
        self.assertEqual(fit["at_lower"], [])
        self.assertLess(self.report["kalman_stationarity_at_fit"], 1e-5)
        for z in self.report["z_scores_of_truth"]:
            self.assertLess(abs(z), 4.0)
        res = self.report["residuals"]
        self.assertAlmostEqual(res["rms_over_sigma"], 1.0, delta=0.3)
        self.assertLess(
            abs(res["lag1_autocorrelation"]), 2.0 * res["lag1_two_sigma_band"]
        )

    def test_laplace_is_close_to_the_grid_posterior_here(self):
        """On this interior case the grid and the Laplace laws agree within 5 percent."""
        cmp = self.report["grid_vs_laplace"]
        for ratio in cmp["sd_ratio_grid_over_laplace"]:
            self.assertAlmostEqual(ratio, 1.0, delta=0.05)
        for shift in cmp["mean_shift_in_laplace_sd"]:
            self.assertLess(abs(shift), 0.3)
        for ratio in cmp["interval_width_ratio_grid_over_laplace"]:
            self.assertAlmostEqual(ratio, 1.0, delta=0.05)
        for gap in cmp["coarse_vs_fine_sd_relative_gap"]:
            self.assertLess(gap, 1e-3)
        self.assertLess(
            self.report["laplace"]["gauss_newton_vs_full_max_relative_gap"], 0.05
        )
        for grid in self.report["grid_posterior"]:
            self.assertLess(grid["edge_mass_fraction"], 1e-6)

    def test_positivity_bound_is_active_for_a_growing_response(self):
        """Data that need negative damping stop at the bound with a valid multiplier."""
        setup = b3.MAIN
        positions = b3.discrete_positions((-0.2, 4.0), setup, 30)
        data = {k: positions[k] for k in range(1, 31)}
        objective = b3.PenalizedObjective(
            b3.make_functional(setup, data, setup.sigma), None, None
        )
        result = b3.fit(objective, (0.3, 3.5), setup.lower, max_evaluations=300)
        self.assertTrue(result["converged"])
        self.assertEqual(result["at_lower"], [0])
        self.assertAlmostEqual(result["theta"][0], setup.lower[0], places=12)
        self.assertGreater(result["lower_multipliers"][0], 0.0)
        self.assertEqual(result["sign_violation"], 0.0)

    def test_independent_runs_give_valid_records(self):
        """Reduced independent runs: no failures, finite records, seeds distinct."""
        runs = b3.run_replicates(
            b3.MAIN,
            "main",
            3,
            steps=50,
            sigma=b3.MAIN.sigma,
            prior=(b3.MAIN.prior_mean, b3.MAIN.prior_sd),
            start=b3.MAIN.prior_mean,
            max_evaluations=300,
        )
        summary = runs["summary"]
        self.assertEqual(summary["failed_runs"], 0)
        self.assertEqual(summary["not_converged_runs"], 0)
        seeds = {r["seed"] for r in runs["runs"]}
        self.assertEqual(len(seeds), 3)
        for r in runs["runs"]:
            self.assertLess(abs(r["theta"][0] - 0.35), 0.1)
            self.assertLess(abs(r["theta"][1] - 4.0), 0.3)
            self.assertLess(r["holdout_rmse"], 0.05)


class DesignTests(unittest.TestCase):
    """Sensor design: additivity, library cross-checks and enumeration."""

    @classmethod
    def setUpClass(cls):
        """Run the design without the out-of-sample loop."""
        profile = b3.Profile("t", 0, 0, 0, 31, 61)
        cls.report = b3.sensor_design(b3.MAIN, profile)

    def test_library_information_and_ranking_match(self):
        """The exact Fisher information of the library equals the sum of rank-one terms."""
        self.assertLess(self.report["library_information_max_relative_gap"], 1e-9)
        self.assertEqual(
            self.report["library_rank_by_D_without_prior"],
            self.report["own_rank_by_D_without_prior"],
        )

    def test_greedy_beats_the_naive_designs_on_its_own_criteria(self):
        """At the pilot the greedy sets have larger D and smaller A than clustered ones."""
        d = self.report["designs"]
        self.assertGreater(d["greedy_D"]["D"], d["uniform"]["D"])
        self.assertGreater(d["greedy_D"]["D"], d["early"]["D"])
        self.assertLess(d["greedy_A"]["A"], d["uniform"]["A"])
        self.assertLess(
            d["greedy_goal"]["goal_variance"], d["uniform"]["goal_variance"]
        )
        for design in d.values():
            self.assertEqual(len(design["steps"]), 8)
            self.assertEqual(len(set(design["steps"])), 8)

    def test_greedy_value_never_beats_the_enumerated_optimum(self):
        """Enumeration recomputed here bounds the greedy result from the right side."""
        gap = self.report["greedy_vs_enumeration_on_thinned_candidates"]
        sigma = b3.MAIN.sigma
        _, rows = b3.prediction_sensitivities(b3.MAIN.prior_mean, b3.MAIN, 50)
        prior = b3.prior_precision(b3.MAIN.prior_sd)

        def logdet(subset):
            lam = b3.madd(b3.information_matrix(rows, subset, sigma), prior)
            return math.log(lam[0][0] * lam[1][1] - lam[0][1] ** 2)

        best = max(itertools.combinations(gap["candidates"], gap["budget"]), key=logdet)
        self.assertEqual(list(best), gap["D"]["optimal"])
        self.assertLessEqual(gap["D"]["greedy_value"], logdet(best) + 1e-12)
        self.assertGreaterEqual(
            gap["goal_variance"]["greedy_value"],
            gap["goal_variance"]["optimal_value"] - 1e-15,
        )


class StoredReportTests(unittest.TestCase):
    """The recorded full run is a complete report that passes its own gates."""

    def setUp(self):
        """Load the stored report."""
        if not RESULT.exists():
            self.skipTest("stored full run not present")
        self.report = json.loads(RESULT.read_text(encoding="utf-8"))

    def test_format_and_gates(self):
        """Required fields exist and the exact-discrete gates hold in the record."""
        r = self.report
        for key in (
            "schema_version",
            "problem_definition",
            "units",
            "assumptions",
            "derivative_provider",
            "backend",
            "optimizer",
            "linear_solver",
            "model_and_mesh_version",
            "seed_lineage",
            "budgets",
            "failure_handling",
            "main_dataset",
            "kkt_or_residual_evidence",
            "validation_plan",
            "unresolved_findings",
            "command",
            "sensor_design",
            "independent_runs",
        ):
            self.assertIn(key, r)
        self.assertEqual(r["schema_version"], b3.SCHEMA_VERSION)
        self.assertEqual(r["profile"], "full")
        self.assertLess(r["verification"]["log_likelihood_identity_max_gap"], 1e-9)
        self.assertTrue(
            r["checkpoint_reproducibility"]["bitwise_identical_value_and_gradient"]
        )
        self.assertTrue(r["main_dataset"]["fit"]["converged"])
        self.assertGreater(len(r["main_dataset"]["objective_history"]), 3)


@unittest.skipUnless(os.environ.get("PROBSTAT_SLOW") == "1", "slow tier")
class ReducedCaseTests(unittest.TestCase):
    """The whole reduced case runs and serializes (about 15 s)."""

    def test_reduced_case_round_trips_through_json(self):
        """The report has no non-finite numbers and carries the exact command."""
        report = b3.run_case("reduced")
        text = json.dumps(report, allow_nan=False)
        self.assertIn("--profile reduced", json.loads(text)["command"])
        self.assertEqual(report["independent_runs"]["main"]["failed_runs"], 0)


if __name__ == "__main__":
    unittest.main()
