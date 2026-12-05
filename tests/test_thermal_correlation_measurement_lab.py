"""Regression tests for ``examples/thermal_correlation_measurement_lab.py``.

Oracles: the closed-form single-node heater step and sensor lag of
FX-16-LAB25-BASELINES and the exact zero-order-hold sensor of
FX-10-ZOH-FIRST-ORDER (stored values, to the last printed digit); the
two-node modal solution against its own energy identity, its single-node
limit and the library backward Euler transient (first-order convergence);
the source-graph covariance against the rank-one form the lab uses; the
Gauss-Newton fit against the library generalized least squares; the
steady-state confounding of two conductances in series; and seeded Monte
Carlo studies judged by their standard error, never by a pinned value.

References:
    [REF-JCGM-100-2008], [REF-BERGMAN-2011], [REF-BAR-SHALOM-LI-KIRUBARAJAN-2001].

"""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from pathlib import Path

from uncertis.foundations import RandomStream
from uncertis.measurement import gls_fusion, heater_step_response

LAB_PATH = (
    Path(__file__).parents[1] / "examples" / "thermal_correlation_measurement_lab.py"
)


def _load_lab():  # type: ignore[no-untyped-def]
    """Import the laboratory as a module without running it.

    References:
        [REF-PYTHON-AST]. No mathematical equation is evaluated.

    """
    name = "_uncertis_thermal_correlation_measurement_lab"
    spec = importlib.util.spec_from_file_location(name, LAB_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab = _load_lab()


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def _session(count: int = 12, seed: int = 11):  # type: ignore[no-untyped-def]
    """Return a plan, its readings at the true parameters and the base covariance.

    References:
        [EQ-MEAS-SRC-001]. No mathematical equation is evaluated.

    """
    stream = RandomStream(seed)
    plan = lab.make_plan(
        stream.child("plan").generator(), lab.TRAIN_POWER, count, lab.TRAIN_END
    )
    truth = lab.build_graph(plan, "t", lab.THETA_TRUE, lab.TAU_SENSOR)
    draw = truth.sample(1, stream.child("draw"))[0]
    readings = [
        lab.T_SINK + m + e
        for m, e in zip(
            lab.predict(lab.THETA_TRUE, plan, lab.TAU_SENSOR), draw, strict=True
        )
    ]
    base = lab.build_graph(
        plan, "t", lab.THETA_TRUE, lab.TAU_SENSOR, heater=0.0
    ).covariance()
    return plan, readings, base


class BaselineTests(StoredValueMixin):
    """The single-node baselines and the zero-order-hold sensor."""

    def test_fx_16_lab25_baselines_lag_and_peak(self) -> None:
        """FX-16-LAB25-BASELINES: lag 0.5966, 0.6664, 0.4087, 0.05532 K; peak 0.7743."""
        checks = lab.baseline_checks()
        for actual, text in zip(
            checks.lags, ("0.5966", "0.6664", "0.4087", "0.05532"), strict=True
        ):
            self.assertStored(actual, text)
        self.assertStored(checks.peak_time, "25.58")
        self.assertStored(checks.peak_lag, "0.7743")

    def test_fx_16_lab25_baselines_energy_balance(self) -> None:
        """FX-16-LAB25-BASELINES: stored plus dissipated energy is 15000 J."""
        stored, dissipated = lab.baseline_checks().energy
        self.assertAlmostEqual(stored + dissipated, 15000.0, delta=1e-9)

    def test_fx_16_lab25_baselines_runge_kutta_convergence(self) -> None:
        """The fixed-step ODE reading converges to the closed form at order four."""
        errors = lab.baseline_checks().rk4_errors
        self.assertLess(errors[2], errors[1])
        self.assertLess(errors[1], errors[0])
        self.assertGreater(errors[0] / errors[1], 12.0)
        self.assertGreater(errors[1] / errors[2], 12.0)
        self.assertLess(errors[2], 1e-4)

    def test_fx_10_zoh_first_order_matches_continuous_step(self) -> None:
        """FX-10-ZOH-FIRST-ORDER: a = 0.8187307531 and z_10 = 0.8646647168."""
        checks = lab.baseline_checks()
        self.assertStored(checks.zoh_pole, "0.8187307531")
        self.assertStored(checks.zoh_step, "0.8646647168")
        self.assertStored(checks.zoh_exact, "0.8646647168")


class TwoNodeTests(unittest.TestCase):
    """Closed form of the two-node network."""

    def test_modal_steady_state_and_initial_rest(self) -> None:
        """The response starts at zero and tends to ``(1/g + 1/s, 1/s)``."""
        for g, s in ((2.0, 1.0), (0.7, 3.0)):
            modal = lab.modal_response(g, s)
            self.assertAlmostEqual(modal.steady[0], 1.0 / g + 1.0 / s, delta=1e-14)
            self.assertAlmostEqual(modal.steady[1], 1.0 / s, delta=1e-14)
            for node in (0, 1):
                self.assertAlmostEqual(
                    lab.unit_response(modal, node, 0.0, 0.0), 0.0, delta=0.0
                )
                late = lab.unit_response(modal, node, 1e6, 0.0)
                self.assertAlmostEqual(late, modal.steady[node], delta=1e-9)
                self.assertAlmostEqual(
                    modal.steady[node] + sum(w[node] for w in modal.weights),
                    0.0,
                    delta=1e-12,
                )

    def test_energy_balance_of_the_closed_form(self) -> None:
        """Stored plus dissipated energy equals ``Q t`` to rounding."""
        for t in (10.0, 300.0, 1500.0):
            self.assertLess(
                abs(lab.network_energy_error(lab.THETA_TRUE, 20.0, t)), 1e-13
            )

    def test_single_node_limit_matches_the_laboratory_baseline(self) -> None:
        """A large ``G_bp`` merges the nodes (single node of FX-16-LAB25-BASELINES)."""
        s = 1.0
        modal = lab.modal_response(1e5, s)
        for t in (10.0, 100.0, 500.0):
            reference = heater_step_response(
                t, 1.0, s, lab.C_BOX + lab.C_PANEL, lab.TAU_SENSOR
            ).sensor_rise
            self.assertAlmostEqual(
                lab.unit_response(modal, 0, t, lab.TAU_SENSOR), reference, delta=2e-4
            )
            self.assertAlmostEqual(
                lab.unit_response(modal, 1, t, lab.TAU_SENSOR), reference, delta=2e-4
            )

    def test_sensor_lags_the_node(self) -> None:
        """The first-order reading is below a rising node, and zero tau is the node."""
        modal = lab.modal_response(*lab.THETA_TRUE)
        for t in (30.0, 200.0, 800.0):
            node = lab.unit_response(modal, 0, t, 0.0)
            self.assertLess(lab.unit_response(modal, 0, t, lab.TAU_SENSOR), node)
        self.assertAlmostEqual(
            lab.unit_response(modal, 1, 50.0, 0.0),
            lab.unit_response(modal, 1, 50.0, 1e-300),
            delta=1e-14,
        )

    def test_backward_euler_converges_linearly_to_the_closed_form(self) -> None:
        """The library transient halves its error when the step halves."""
        errors, energy = lab.library_transient_errors(
            lab.THETA_TRUE, lab.TAU_SENSOR, (60.0, 300.0, 1200.0)
        )
        self.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.15)
        self.assertAlmostEqual(errors[1] / errors[2], 2.0, delta=0.15)
        self.assertLess(energy, 1e-8)

    def test_flight_temperature_integration_error_is_separate_and_small(self) -> None:
        """The backward Euler flight error falls with the step and is below u."""
        errors, energy = lab._flight_integration_error(lab.THETA_TRUE)
        self.assertGreater(errors[0], errors[1])
        self.assertGreater(errors[1], errors[2])
        self.assertAlmostEqual(errors[0] / errors[1], 2.0, delta=0.2)
        self.assertLess(errors[2], 0.02)
        self.assertLess(energy, 1e-8)

    def test_flight_gradient_is_the_steady_gradient_at_late_times(self) -> None:
        """For a long flight the gradient is ``(-Q/g^2, -Q/s^2)``."""
        saved = lab.FLIGHT_END
        lab.FLIGHT_END = 1e7
        try:
            gradient = lab.flight_gradient(lab.THETA_TRUE)
        finally:
            lab.FLIGHT_END = saved
        g, s = lab.THETA_TRUE
        self.assertAlmostEqual(gradient[0], -lab.FLIGHT_POWER / g**2, delta=1e-5)
        self.assertAlmostEqual(gradient[1], -lab.FLIGHT_POWER / s**2, delta=1e-5)


class SourceGraphTests(unittest.TestCase):
    """The covariance of the readings keeps the shared sources."""

    def test_graph_covariance_equals_the_rank_one_form(self) -> None:
        """The heater column is the rise: graph and ``covariance_at`` agree."""
        plan, _, base = _session()
        graph = lab.build_graph(plan, "t", lab.THETA_PILOT, lab.TAU_SENSOR).covariance()
        rank_one = lab.covariance_at(base, plan, lab.THETA_PILOT, lab.TAU_SENSOR)
        for i in range(len(graph)):
            for j in range(len(graph)):
                self.assertAlmostEqual(graph[i][j], rank_one[i][j], delta=1e-12)

    def test_shared_reference_offset_and_noise_entries(self) -> None:
        """Entries are the sum of the sources two readings really share."""
        plan, _, base = _session()
        rise = lab.predict(lab.THETA_PILOT, plan, lab.TAU_SENSOR)
        cov = lab.covariance_at(base, plan, lab.THETA_PILOT, lab.TAU_SENSOR)
        count = len(plan.nodes) // 2
        i, j = 2, count + 3  # box reading and panel reading: only the reference
        self.assertAlmostEqual(
            cov[i][j],
            lab.U_REFERENCE**2 + lab.U_HEATER**2 * rise[i] * rise[j],
            delta=1e-12,
        )
        k = 5  # two box readings: reference and channel offset
        self.assertAlmostEqual(
            cov[i][k],
            lab.U_REFERENCE**2 + lab.U_OFFSET**2 + lab.U_HEATER**2 * rise[i] * rise[k],
            delta=1e-12,
        )
        self.assertAlmostEqual(
            cov[i][i],
            lab.U_REFERENCE**2
            + lab.U_OFFSET**2
            + lab.U_NOISE**2
            + lab.U_HEATER**2 * rise[i] ** 2,
            delta=1e-12,
        )

    def test_independent_covariance_keeps_only_the_variances(self) -> None:
        """Treating the shared sources as independent keeps the diagonal."""
        plan, _, base = _session()
        cov = lab.covariance_at(base, plan, lab.THETA_PILOT, lab.TAU_SENSOR)
        diag = lab.independent_covariance(cov)
        self.assertEqual(diag[3][3], cov[3][3])
        self.assertEqual(diag[3][4], 0.0)


class EstimationTests(unittest.TestCase):
    """Gauss-Newton generalized least squares and identifiability."""

    def test_fit_agrees_with_library_gls_at_the_solution(self) -> None:
        """One more GLS step from the fit does not move it; covariances agree."""
        plan, readings, base = _session()
        fit, cov = lab.fit_two_pass(readings, plan, base, lab.TAU_SENSOR)
        self.assertTrue(fit.converged)
        residual = [
            y - lab.T_SINK - m
            for y, m in zip(
                readings, lab.predict(fit.theta, plan, lab.TAU_SENSOR), strict=True
            )
        ]
        design = list(zip(*lab.jacobian(fit.theta, plan, lab.TAU_SENSOR), strict=True))
        solution = gls_fusion(residual, cov, design)
        for i in range(2):
            self.assertLess(abs(solution.estimate[i]) / fit.theta[i], 1e-7)
            for j in range(2):
                self.assertAlmostEqual(
                    solution.covariance[i][j] / fit.covariance[i][j],
                    1.0,
                    delta=1e-8,
                )
        self.assertAlmostEqual(solution.chi_square, fit.chi_square, delta=1e-6)

    def test_noise_free_data_are_recovered_exactly(self) -> None:
        """With zero errors the fit returns the true conductances."""
        plan, _, base = _session()
        exact = [lab.T_SINK + v for v in lab.predict(lab.THETA_TRUE, plan, 20.0)]
        fit, _ = lab.fit_two_pass(exact, plan, base, lab.TAU_SENSOR)
        self.assertAlmostEqual(fit.theta[0], lab.G_BP_TRUE, delta=1e-7)
        self.assertAlmostEqual(fit.theta[1], lab.G_PS_TRUE, delta=1e-7)
        self.assertLess(fit.chi_square, 1e-9)

    def test_steady_readings_of_the_box_alone_cannot_separate_the_links(self) -> None:
        """Series conductances: a steady box-only design is singular."""
        columns, cov = lab.steady_design(lab.THETA_TRUE, (10.0, 20.0, 30.0), (0,))
        summary = lab.information_summary("steady", columns, cov, lab.THETA_TRUE)
        self.assertLess(summary.eigenvalue_ratio, 1e-12)
        self.assertEqual(summary.u_g_bp, math.inf)

    def test_calibration_or_a_second_sensor_restores_estimability(self) -> None:
        """An independent calibration of ``G_ps``, or the panel sensor, helps."""
        columns, cov = lab.steady_design(lab.THETA_TRUE, (10.0, 20.0, 30.0), (0,))
        calibrated = lab.information_summary(
            "steady", columns, cov, lab.THETA_TRUE, prior_sd=0.01
        )
        self.assertTrue(math.isfinite(calibrated.u_g_bp))
        self.assertGreater(calibrated.eigenvalue_ratio, 1e-3)
        columns, cov = lab.steady_design(lab.THETA_TRUE, (10.0, 20.0, 30.0), (0, 1))
        both = lab.information_summary("steady", columns, cov, lab.THETA_TRUE)
        self.assertGreater(both.eigenvalue_ratio, 1e-2)

    def test_goal_oriented_uncertainty_of_the_flight_temperature(self) -> None:
        """The flight uncertainty is ``sqrt(g^T I^-1 g)`` for the information."""
        plan, _, base = _session()
        cov = lab.covariance_at(base, plan, lab.THETA_TRUE, lab.TAU_SENSOR)
        columns = lab.jacobian(lab.THETA_TRUE, plan, lab.TAU_SENSOR)
        summary = lab.information_summary("t", columns, cov, lab.THETA_TRUE)
        fit_cov = lab.fit_conductances(
            [lab.T_SINK + v for v in lab.predict(lab.THETA_TRUE, plan, 20.0)],
            plan,
            lab.make_whitener(cov),
            lab.TAU_SENSOR,
            lab.THETA_TRUE,
        ).covariance
        gradient = lab.flight_gradient(lab.THETA_TRUE)
        variance = sum(
            gradient[i] * fit_cov[i][j] * gradient[j]
            for i in range(2)
            for j in range(2)
        )
        self.assertAlmostEqual(summary.u_flight, math.sqrt(variance), delta=1e-9)


class MonteCarloTests(unittest.TestCase):
    """Seeded studies judged by their standard error."""

    @classmethod
    def setUpClass(cls) -> None:
        """Run one replicate study shared by the checks below."""
        stream = RandomStream(lab.SEED)
        rng = stream.child("plans").generator()
        cls.train = lab.make_plan(
            rng, lab.TRAIN_POWER, lab.READINGS_TRAIN, lab.TRAIN_END
        )
        cls.holdout = lab.make_plan(
            rng, lab.HOLDOUT_POWER, lab.READINGS_HOLDOUT, lab.HOLDOUT_END
        )
        cls.count = 40
        cls.summary = lab.run_replicates(
            cls.train, cls.holdout, cls.count, stream.child("monte-carlo")
        )

    def test_sensor_model_gives_unbiased_conductances_with_honest_bands(self) -> None:
        """Bias is below 3.5 standard errors; claimed sd matches the observed sd."""
        s = self.summary
        for i in range(2):
            se = s.sd_with[i] / math.sqrt(s.replicates)
            self.assertLess(abs(s.mean_with[i] - lab.THETA_TRUE[i]), 3.5 * se)
            self.assertAlmostEqual(s.claimed_with[i] / s.sd_with[i], 1.0, delta=0.3)

    def test_coverage_of_95_percent_intervals_across_seeds(self) -> None:
        """Coverage of the conductances and the flight temperature is near 0.95."""
        s = self.summary
        tolerance = 4.0 * math.sqrt(0.95 * 0.05 / s.replicates)
        for value in (*s.coverage_with, s.flight_coverage):
            self.assertLess(abs(value - 0.95), tolerance)

    def test_holdout_coverage_across_seeds(self) -> None:
        """The held-out pulse falls inside its predictive bands at the stated rate."""
        s = self.summary
        tolerance = 4.0 * math.sqrt(0.95 * 0.05 / s.replicates)
        self.assertLess(abs(s.holdout_pass - 0.95), tolerance)
        points = s.replicates * 2 * lab.READINGS_HOLDOUT
        self.assertLess(
            abs(s.holdout_point_coverage - 0.95),
            4.0 * math.sqrt(0.0475 / points) + 0.02,
        )

    def test_ignoring_the_sensor_lag_biases_the_conductance(self) -> None:
        """Negative case: the unlagged fit is far from the truth, bands useless."""
        s = self.summary
        self.assertGreater(abs(lab.bias_se(s, 0)), 20.0)
        self.assertLess(s.mean_without[0], lab.G_BP_TRUE - 0.1)
        self.assertEqual(s.coverage_without[0], 0.0)
        # The first-order formula has the right sign and size (to 30 %).
        simulated = s.mean_without[0] - lab.G_BP_TRUE
        self.assertLess(s.first_order_bias[0], 0.0)
        self.assertAlmostEqual(s.first_order_bias[0] / simulated, 1.0, delta=0.3)

    def test_treating_the_shared_sources_as_independent_misstates_the_spread(
        self,
    ) -> None:
        """Negative case: the independent covariance claims a smaller sd than it has."""
        s = self.summary
        for i in range(2):
            self.assertLess(s.claimed_independent[i], 0.85 * s.sd_independent[i])
            self.assertGreater(s.sd_independent[i], s.sd_with[i])

    def test_conformity_probability_is_a_normal_cdf(self) -> None:
        """The probability of meeting a limit follows from the claimed sd."""
        results = lab.run_analysis(4)
        t, u, _, _ = results.flight
        expected = 0.5 * math.erfc(-(lab.FLIGHT_LIMIT - t) / (u * math.sqrt(2.0)))
        self.assertAlmostEqual(results.conformity, expected, delta=1e-12)
        self.assertLess(results.naive_flight[2], 0.01)


if __name__ == "__main__":
    unittest.main()
