"""Guard branches of the lumped thermal-network correlation module.

The networks are the smallest ones with a closed form. A free node with heat
capacity ``C`` joined to a boundary node at ``T_b`` by a conductance ``G`` and
heated by ``Q`` has the steady state ``T = T_b + Q / G`` and, for a scale
``theta`` of ``G``, the sensitivity ``dT/dtheta = -Q / (G theta^2)``. One
backward Euler step of ``dt`` from ``T_0`` gives
``T_1 = (C T_0 / dt + Q + G T_b) / (C / dt + G)``. A radiative link of value
``R`` adds ``-4 R T^3`` to the Jacobian. With a discrepancy level ``tau`` and
``R`` records, the whitened data covariance is ``sigma^2 I + tau^2 1 1'`` per
sensor, which gives the Laplace precision written out in the test that uses it.
Refusals are asserted by exception type and a fragment of the message.
"""

from __future__ import annotations

import dataclasses
import math
import unittest

from uncertis.inverse.identification.thermal_network import (
    SteadyTest,
    ThermalCorrelationProblem,
    ThermalLink,
    ThermalModel,
    ThermalNetwork,
    ThermalParameter,
    ThermalPosterior,
    ThermalSolveError,
    TransientTest,
    check_thermal_jacobian,
    constant_power,
    demo_spacecraft_model,
    identifiability_report,
    predict_flight,
    profile_log_parameter,
    simulate_thermal_data,
    simulate_transient,
    step_power,
    thermal_laplace,
    thermal_tmcmc,
)

_G = 2.0
_C = 100.0
_TB = 290.0


def _conductive(first: int = 0, second: int = 1) -> ThermalNetwork:
    """Return one free node and one boundary node joined by ``G = 2`` W/K."""
    return ThermalNetwork(
        ("node", "wall"), (_C,), (ThermalLink(first, second, _G),), ()
    )


def _radiative(first: int = 0, second: int = 1) -> ThermalNetwork:
    """Return one free node and one boundary node joined by a radiative link."""
    return ThermalNetwork(
        ("node", "wall"), (_C,), (), (ThermalLink(first, second, 1e-9),)
    )


def _model(network: ThermalNetwork, kind: str = "conductive") -> ThermalModel:
    """Return the model with one scale on the single link of ``network``."""
    return ThermalModel(network, (ThermalParameter("g", kind, (0,)),))  # type: ignore[arg-type]


def _problem(**options: object) -> ThermalCorrelationProblem:
    """Return a two-test problem whose data are exact for ``theta = 1``.

    ``T = 290 + Q / 2`` gives 295 K at 10 W and 300 K at 20 W.
    """
    tests = (SteadyTest((10.0,), (_TB,)), SteadyTest((20.0,), (_TB,)))
    return ThermalCorrelationProblem(
        _model(_conductive()),
        (0,),
        tests,
        (295.0, 300.0),
        noise_sd=0.1,
        **options,  # type: ignore[arg-type]
    )


class NetworkConstructionTests(unittest.TestCase):
    """ThermalNetwork validation, with_link and the Jacobian ordering."""

    def test_link_entries_must_be_links(self) -> None:
        """A tuple entry that is not a ThermalLink is a TypeError."""
        with self.assertRaisesRegex(TypeError, "entries must be ThermalLink"):
            ThermalNetwork(("a", "b"), (1.0,), ((0, 1, 1.0),), ())  # type: ignore[arg-type]

    def test_link_indices_must_be_integers(self) -> None:
        """A float node index is a TypeError, not a silent truncation."""
        with self.assertRaisesRegex(TypeError, "link indices must be integers"):
            ThermalNetwork(("a", "b"), (1.0,), (ThermalLink(0.5, 1, 1.0),), ())  # type: ignore[arg-type]

    def test_with_link_adds_a_radiative_link(self) -> None:
        """A radiative link is appended to the radiative tuple only."""
        base = _conductive()
        extended = base.with_link("radiative", 0, 1, 3e-9)
        self.assertEqual(extended.conductive, base.conductive)
        self.assertEqual(extended.radiative, (ThermalLink(0, 1, 3e-9),))

    def test_with_link_refuses_an_unknown_kind(self) -> None:
        """Only 'conductive' and 'radiative' exist."""
        with self.assertRaisesRegex(ValueError, "kind must be"):
            _conductive().with_link("convective", 0, 1, 1.0)  # type: ignore[arg-type]

    def test_jacobian_with_the_boundary_node_listed_first(self) -> None:
        """The order of the two ends of a link does not change the Jacobian.

        Inflow into the free node is ``G (T_b - T)``, so ``d/dT = -G``; a
        radiative link adds ``-4 R T^3``. Both are checked with the boundary
        node as ``first``.
        """
        conductive = _conductive(1, 0).jacobian_temperature([300.0], [_TB])
        self.assertEqual(conductive, ((-_G,),))
        radiative = _radiative(1, 0).jacobian_temperature([300.0], [_TB])
        self.assertAlmostEqual(radiative[0][0] / (-4e-9 * 300.0**3), 1.0, delta=1e-14)


class PowerScheduleTests(unittest.TestCase):
    """step_power validation."""

    def test_switch_time_must_not_be_negative(self) -> None:
        """A step before time zero is refused."""
        with self.assertRaisesRegex(ValueError, "switch_time must be non-negative"):
            step_power((1.0,), (2.0,), -1.0)


class TransientTests(unittest.TestCase):
    """Backward Euler on a single node, and the validation of transient tests."""

    def test_backward_euler_matches_the_recursion(self) -> None:
        """Two steps from ``T_0 = 290`` with ``C=100, G=2, Q=10, dt=10``.

        ``T_1 = (10 * 290 + 10 + 580) / 12`` and
        ``T_2 = (10 * T_1 + 10 + 580) / 12``; the system is linear in ``T`` so
        Newton lands in one iteration and the agreement is rounding only.
        """
        test = TransientTest(constant_power([10.0]), (_TB,), 10.0, 2, (1, 2))
        response = simulate_transient(_conductive(), test, initial=[290.0])
        t1 = (10.0 * 290.0 + 10.0 + 2.0 * _TB) / 12.0
        t2 = (10.0 * t1 + 10.0 + 2.0 * _TB) / 12.0
        self.assertTrue(response.converged)
        self.assertAlmostEqual(response.temperatures[1][0], t1, delta=1e-9)
        self.assertAlmostEqual(response.temperatures[2][0], t2, delta=1e-9)

    def test_model_simulate_uses_the_initial_state_of_the_test(self) -> None:
        """With ``test.initial`` given the steady start is not computed."""
        test = TransientTest(
            constant_power([10.0]), (_TB,), 10.0, 1, (1,), initial=(290.0,)
        )
        response, sensitivities = _model(_conductive()).simulate([1.0], test)
        self.assertEqual(sensitivities, ())
        self.assertAlmostEqual(
            response.temperatures[1][0], (2900.0 + 10.0 + 2.0 * _TB) / 12.0, delta=1e-9
        )

    def test_sensor_response_of_a_transient_test(self) -> None:
        """The sensor record at a sample step is the node temperature there."""
        test = TransientTest(
            constant_power([10.0]), (_TB,), 10.0, 1, (1,), initial=(290.0,)
        )
        record = _model(_conductive()).sensor_response([1.0], test, [0]).records
        self.assertAlmostEqual(
            record[0][0], (2900.0 + 10.0 + 2.0 * _TB) / 12.0, delta=1e-9
        )

    def test_sensor_response_refuses_other_test_types(self) -> None:
        """Only steady and transient tests have a sensor response."""
        with self.assertRaisesRegex(TypeError, "SteadyTest or a TransientTest"):
            _model(_conductive()).sensor_response([1.0], "test", [0])  # type: ignore[arg-type]

    def test_transient_sensitivity_matches_the_derivative_of_the_recursion(
        self,
    ) -> None:
        """``dT_1/dtheta`` for ``T_1 = (C T_0/dt + Q + G theta T_b)/(C/dt + G theta)``.

        The quotient rule at ``theta = 1`` gives
        ``G (T_b C/dt - C T_0/dt - Q) / (C/dt + G)^2 = 2 (2900 - 2900 - 10) / 144``
        for a fixed start (its sensitivity is zero).
        """
        test = TransientTest(
            constant_power([10.0]), (_TB,), 10.0, 1, (1,), initial=(290.0,)
        )
        response = _model(_conductive()).sensor_response(
            [1.0], test, [0], jacobian=True
        )
        self.assertAlmostEqual(response.jacobians[0][0][0], -20.0 / 144.0, delta=1e-9)

    def test_newton_failure_is_reported_not_hidden(self) -> None:
        """One Newton iteration cannot reach the tolerance from far away.

        The response must say ``converged=False`` with the step and the
        reason in ``stop_reason``.
        """
        test = TransientTest(constant_power([1000.0]), (_TB,), 100.0, 3, (1, 3))
        response = simulate_transient(
            _radiative(), test, initial=[290.0], max_iterations=1
        )
        self.assertFalse(response.converged)
        self.assertIn("step 1", response.stop_reason)
        self.assertIn("max_iterations", response.stop_reason)

    def test_transient_validation(self) -> None:
        """Type of network, callable power, sample steps and initial state."""
        good = TransientTest(constant_power([1.0]), (_TB,), 1.0, 2, (1, 2))
        with self.assertRaisesRegex(TypeError, "network must be a ThermalNetwork"):
            simulate_transient("net", good, initial=[290.0])  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "power must be a callable"):
            simulate_transient(
                _conductive(),
                dataclasses.replace(good, power=5.0),  # type: ignore[arg-type]
                initial=[290.0],
            )
        with self.assertRaisesRegex(TypeError, "sample_steps must be integers"):
            simulate_transient(
                _conductive(),
                dataclasses.replace(good, sample_steps=(1.0,)),  # type: ignore[arg-type]
                initial=[290.0],
            )
        with self.assertRaisesRegex(ValueError, "initial has length 2, expected 1"):
            simulate_transient(
                _conductive(),
                dataclasses.replace(good, initial=(290.0, 291.0)),
                initial=[290.0],
            )

    def test_unsolvable_start_and_transient_are_errors(self) -> None:
        """A power the network cannot balance raises ThermalSolveError.

        With 1e20 W on a radiative link the Newton line search fails, both
        for the steady start (``test.initial`` absent) and for a transient
        step of 1e6 s from 290 K; neither result may be returned as a solution.
        """
        model = _model(_radiative(), "radiative")
        absent = TransientTest(constant_power([1e20]), (_TB,), 1.0, 2, (1, 2))
        with self.assertRaisesRegex(ThermalSolveError, "initial steady state failed"):
            model.simulate([1.0], absent)
        with self.assertRaisesRegex(ThermalSolveError, "steady solve failed"):
            model.simulate([1.0], absent, sensitivity=True)
        given = dataclasses.replace(absent, initial=(_TB,), step=1e6)
        with self.assertRaisesRegex(ThermalSolveError, "transient failed"):
            model.sensor_response([1.0], given, [0])


class ModelConstructionTests(unittest.TestCase):
    """ThermalModel validation and steady-state sensitivities."""

    def test_parameter_group_validation(self) -> None:
        """Each malformed parameter group is refused with its reason."""
        net = _conductive()
        with self.assertRaisesRegex(TypeError, "network must be a ThermalNetwork"):
            ThermalModel("net", (ThermalParameter("g", "conductive", (0,)),))  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "parameters must be ThermalParameter"):
            ThermalModel(net, ("g",))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "names must be distinct"):
            ThermalModel(
                net,
                (
                    ThermalParameter("g", "conductive", (0,)),
                    ThermalParameter("g", "radiative", (0,)),
                ),
            )
        with self.assertRaisesRegex(ValueError, "kind must be"):
            ThermalModel(net, (ThermalParameter("g", "thermal", (0,)),))  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least one link"):
            ThermalModel(net, (ThermalParameter("g", "conductive", ()),))
        with self.assertRaisesRegex(TypeError, "link indices must be integers"):
            ThermalModel(net, (ThermalParameter("g", "conductive", (0.5,)),))  # type: ignore[arg-type]

    def test_steady_sensitivity_with_the_boundary_listed_first(self) -> None:
        """``dT/dtheta = -Q / (G theta^2) = -5`` for ``Q = 10``, ``G = 2``.

        The link joins the wall to the node (boundary index first); the
        temperature and the sensitivity must equal those of the reverse order.
        """
        for network in (_conductive(0, 1), _conductive(1, 0)):
            with self.subTest(first=network.conductive[0].first):
                state, sens = _model(network).steady(
                    [1.0], SteadyTest((10.0,), (_TB,)), sensitivity=True
                )
                self.assertAlmostEqual(state.temperatures[0], 295.0, delta=1e-9)
                assert sens is not None
                self.assertAlmostEqual(sens[0][0], -5.0, delta=1e-9)

    def test_failed_steady_with_sensitivity_is_an_error(self) -> None:
        """A steady solve that stops on its iteration limit gives no sensitivities."""
        model = _model(_radiative(), "radiative")
        test = SteadyTest((1000.0,), (_TB,))
        state, sens = model.steady([1.0], test, max_iterations=1)
        self.assertFalse(state.converged)
        self.assertIsNone(sens)
        with self.assertRaisesRegex(ThermalSolveError, "steady solve failed"):
            model.steady([1.0], test, sensitivity=True, max_iterations=1)

    def test_sensor_and_noise_validation(self) -> None:
        """Sensor lists and the noise level of synthetic data are validated."""
        model = _model(_conductive())
        test = SteadyTest((10.0,), (_TB,))
        with self.assertRaisesRegex(ValueError, "at least one sensor"):
            model.sensor_response([1.0], test, [])
        with self.assertRaisesRegex(TypeError, "sensor indices must be integers"):
            model.sensor_response([1.0], test, [0.0])  # type: ignore[list-item]
        with self.assertRaisesRegex(ValueError, "noise_sd must be non-negative"):
            simulate_thermal_data(model, [1.0], [0], [test], -0.1)


class ProblemTests(unittest.TestCase):
    """ThermalCorrelationProblem construction, prior and likelihood."""

    def test_constructor_guards(self) -> None:
        """Type of model and tests, and the shape of the priors."""
        model = _model(_conductive())
        test = SteadyTest((10.0,), (_TB,))
        with self.assertRaisesRegex(TypeError, "model must be a ThermalModel"):
            ThermalCorrelationProblem("m", (0,), (test,), (295.0,), noise_sd=0.1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "tests must be SteadyTest"):
            ThermalCorrelationProblem(model, (0,), ("x",), (295.0,), noise_sd=0.1)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, r"discrepancy_prior must be \(median"):
            ThermalCorrelationProblem(
                model,
                (0,),
                (test,),
                (295.0,),
                noise_sd=0.1,
                discrepancy_prior=(1.0,),  # type: ignore[arg-type]
            )

    def test_accessors_and_sequence_prior_sd(self) -> None:
        """A one-entry sequence prior sd is accepted; accessors report the inputs."""
        problem = _problem(prior_log_sd=(0.25,))
        self.assertEqual(problem.prior_log_sd, (0.25,))
        self.assertEqual(problem.data, (295.0, 300.0))
        self.assertEqual(problem.noise_sd, 0.1)
        self.assertEqual(problem.records, 2)
        self.assertEqual(len(problem.tests), 2)
        self.assertEqual(problem.prior_log_median, (0.0,))

    def test_negative_discrepancy_level_is_refused(self) -> None:
        """``tau`` is a standard deviation and cannot be negative."""
        with self.assertRaisesRegex(ValueError, "tau must be non-negative"):
            _problem().whitened_residual([0.0], -1.0)

    def test_log_prior_and_posterior_with_a_discrepancy(self) -> None:
        """At the prior medians the log prior is ``-sum(log s + log(2 pi) / 2)``.

        With ``s = (0.5, 1)``: ``-(log 0.5 + log 1 + log 2 pi) = log(1/pi)``.
        At ``v = (0, 0)`` (``theta = 1``, ``tau = 1``) the exact data have a
        zero residual, so ``log L = -(m log 2 pi + m log sigma^2 +
        n_s log(1 + R tau^2 / sigma^2)) / 2`` with ``m = R = 2``, ``n_s = 1``,
        ``sigma = 0.1``; the posterior is their sum.
        """
        problem = _problem(discrepancy_prior=(1.0, 1.0))
        self.assertTrue(problem.has_discrepancy)
        self.assertEqual(problem.discrepancy_prior, (0.0, 1.0))
        prior = problem.log_prior([0.0, 0.0])
        self.assertAlmostEqual(prior, -math.log(math.pi), delta=1e-13)
        log_like = -0.5 * (
            2.0 * math.log(2.0 * math.pi)
            + 2.0 * math.log(0.01)
            + math.log(1.0 + 2.0 / 0.01)
        )
        posterior = problem.log_posterior_unnormalized([0.0, 0.0])
        self.assertAlmostEqual(posterior, prior + log_like, delta=1e-12)

    def test_prior_sample_has_a_discrepancy_entry(self) -> None:
        """A draw has ``p + 1`` entries when a discrepancy prior is present."""
        import random

        problem = _problem(discrepancy_prior=(1.0, 1.0))
        self.assertEqual(len(problem.prior_sample(random.Random(3))), 2)
        self.assertEqual(len(_problem().prior_sample(random.Random(3))), 1)

    def test_check_thermal_jacobian_type(self) -> None:
        """A non-problem is a TypeError."""
        with self.assertRaisesRegex(TypeError, "ThermalCorrelationProblem"):
            check_thermal_jacobian("p", [0.0])  # type: ignore[arg-type]


class LaplaceTests(unittest.TestCase):
    """thermal_laplace argument handling and the discrepancy branches."""

    def test_type_guards_of_the_analysis_functions(self) -> None:
        """Every entry point refuses an object of the wrong type."""
        problem = _problem()
        laplace = thermal_laplace(problem)
        with self.assertRaisesRegex(TypeError, "ThermalCorrelationProblem"):
            thermal_laplace("p")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "ThermalCorrelationProblem"):
            thermal_tmcmc("p")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "ThermalCorrelationProblem"):
            profile_log_parameter("p", [0.0], 0, [-0.1, 0.1])  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "ThermalLaplace"):
            identifiability_report("l")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "ThermalPosterior"):
            predict_flight("p", SteadyTest((10.0,), (_TB,)), [0])  # type: ignore[arg-type]
        self.assertIsNotNone(laplace)

    def test_fixed_discrepancy_level_posterior_variance(self) -> None:
        """Fixed ``tau = 0.5`` gives a closed-form posterior variance.

        ``T = 290 + Q / (2 theta)`` so ``dT/du = -Q/2 = (-5, -10)`` at
        ``u = 0``. With ``R = 2`` records the whitening shrinks the mean
        direction by ``sigma^2 / (sigma^2 + R tau^2) = 0.01/0.51``; the
        Gauss-Newton precision is
        ``[J'(I-P)J + shrink^2 J'PJ] / sigma^2 + 1/s^2`` with
        ``J'PJ = 2 * 7.5^2 = 112.5``, ``J'(I-P)J = 125 - 112.5 = 12.5`` and
        ``s = 0.5``. The data are exact, so the MAP is the prior median.
        """
        problem = _problem(discrepancy_prior=(1.0, 1.0))
        result = thermal_laplace(problem, tau=0.5)
        self.assertEqual(result.tau, 0.5)
        self.assertAlmostEqual(result.u_map[0], 0.0, delta=1e-9)
        precision = (12.5 + (0.01 / 0.51) * 112.5) / 0.01 + 1.0 / 0.25
        assert result.covariance is not None
        self.assertAlmostEqual(result.covariance[0][0] * precision, 1.0, delta=1e-8)

    def test_scan_over_the_discrepancy_level(self) -> None:
        """Without ``tau`` a grid of levels is scanned and one is chosen."""
        problem = _problem(discrepancy_prior=(1.0, 1.0))
        result = thermal_laplace(problem, tau_grid_size=5)
        self.assertEqual(len(result.tau_grid), 5)
        self.assertEqual(len(result.tau_scores), 5)
        self.assertIn(result.tau, result.tau_grid)
        with self.assertRaisesRegex(ValueError, "tau_grid_size must be at least 3"):
            thermal_laplace(problem, tau_grid_size=2)

    def test_missing_covariance_is_refused(self) -> None:
        """Without a posterior covariance no spread or sample is available."""
        result = dataclasses.replace(thermal_laplace(_problem()), covariance=None)
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            result.standard_deviations()
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            result.correlation()
        with self.assertRaisesRegex(ValueError, "not positive definite"):
            result.sample(3)

    def test_profile_with_a_negative_discrepancy_level(self) -> None:
        """The level of a profile is validated like every other ``tau``."""
        with self.assertRaisesRegex(ValueError, "tau must be non-negative"):
            profile_log_parameter(_problem(), [0.0], 0, [-0.1, 0.0, 0.1], tau=-1.0)


class PosteriorTests(unittest.TestCase):
    """ThermalPosterior summaries and the TMCMC wrapper."""

    def test_discrepancy_samples_are_exponentiated(self) -> None:
        """``tau = exp(last entry)``; without a discrepancy there are none."""
        with_disc = ThermalPosterior(
            _problem(discrepancy_prior=(1.0, 1.0)),
            ((0.0, math.log(2.0)),),
            "laplace",
            True,
            math.nan,
            None,
        )
        self.assertAlmostEqual(with_disc.tau_samples()[0], 2.0, delta=1e-15)
        self.assertEqual(with_disc.theta_samples(), ((1.0,),))
        without = ThermalPosterior(
            _problem(), ((0.0,),), "laplace", True, math.nan, None
        )
        self.assertEqual(without.tau_samples(), ())

    def test_covariance_needs_two_samples(self) -> None:
        """A sample covariance with one sample is undefined."""
        single = ThermalPosterior(
            _problem(), ((0.0,),), "laplace", True, math.nan, None
        )
        with self.assertRaisesRegex(ValueError, "at least two samples"):
            single.covariance_log()

    def test_sample_correlation_of_collinear_draws(self) -> None:
        """Draws ``(0, 0), (1, 2), (2, 4)`` have covariance ``[[1, 2], [2, 4]]``.

        The correlation is therefore exactly 1; the arithmetic is on small
        integers so the match is exact up to one rounding of a square root.
        """
        model = ThermalModel(
            ThermalNetwork(
                ("n", "wall"),
                (_C,),
                (ThermalLink(0, 1, 2.0), ThermalLink(0, 1, 3.0)),
                (),
            ),
            (
                ThermalParameter("a", "conductive", (0,)),
                ThermalParameter("b", "conductive", (1,)),
            ),
        )
        problem = ThermalCorrelationProblem(
            model, (0,), (SteadyTest((10.0,), (_TB,)),), (292.0,), noise_sd=0.1
        )
        posterior = ThermalPosterior(
            problem,
            ((0.0, 0.0), (1.0, 2.0), (2.0, 4.0)),
            "laplace",
            True,
            math.nan,
            None,
        )
        self.assertEqual(posterior.covariance_log(), ((1.0, 2.0), (2.0, 4.0)))
        correlation = posterior.correlation()
        self.assertAlmostEqual(correlation[0][1], 1.0, delta=1e-15)

    def test_tmcmc_names_the_discrepancy(self) -> None:
        """With a discrepancy prior the sampled vector carries ``log_tau``."""
        problem = _problem(discrepancy_prior=(1.0, 1.0))
        posterior = thermal_tmcmc(problem, particles=30, seed=1)
        assert posterior.tmcmc is not None
        self.assertEqual(tuple(posterior.tmcmc.names), ("log_g", "log_tau"))
        self.assertEqual(len(posterior.tau_samples()), 30)


class DemoModelTests(unittest.TestCase):
    """Argument validation of the bundled demonstration model."""

    def test_extra_radiator_must_not_be_negative(self) -> None:
        """A negative unmodelled coupling is refused."""
        with self.assertRaisesRegex(ValueError, "extra_panel_radiator must be non-neg"):
            demo_spacecraft_model(-0.1)


if __name__ == "__main__":
    unittest.main()
