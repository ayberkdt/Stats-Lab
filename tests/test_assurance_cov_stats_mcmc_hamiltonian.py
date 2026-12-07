"""Guard branches of the Hamiltonian Monte Carlo and No-U-Turn samplers.

Refusals are driven with an input that breaks exactly one documented condition.
The leapfrog utility is checked against the harmonic oscillator
``log p(x) = -x^2 / 2`` (gradient ``-x``), whose one-step map for ``eps = 1`` from
``(x, p) = (1, 0)`` is, by hand,

    p_half = 0 + (1/2)(-1) = -1/2,  x' = 1 + 1 (-1/2) = 1/2,
    p' = -1/2 + (1/2)(-1/2) = -3/4.

A flat log-density has an unchanged energy along every trajectory, so the step
size heuristic doubles ``eps`` from 1 until the next doubling would exceed
``1e10``: the result is ``2**33 = 8589934592``.

References:
    [REF-HOFFMAN-GELMAN-2014], [REF-NEAL-2011], [REF-BETANCOURT-2017].

"""

from __future__ import annotations

import math
import unittest

from uncertis.stats.inference.mcmc.hamiltonian import (
    HamiltonianChainStatistics,
    HamiltonianResult,
    _DualAveraging,
    _leapfrog_step,
    _log_add_exp,
    _Metric,
    _Point,
    _Target,
    _window_metric,
    hamiltonian_energy,
    hamiltonian_monte_carlo,
    leapfrog,
    no_u_turn_sampler,
)


def oscillator(x) -> float:
    """Return the standard normal log-density up to a constant."""
    return -0.5 * x[0] ** 2


def oscillator_gradient(x) -> list[float]:
    """Return the gradient ``-x`` of :func:`oscillator`."""
    return [-x[0]]


def statistics(**overrides) -> HamiltonianChainStatistics:
    """Return a statistics record with placeholder values and overrides."""
    values = {
        "step_size": 0.5,
        "inverse_metric": ((1.0,),),
        "metric": "diag",
        "divergent_iterations": (),
        "warmup_divergences": 0,
        "acceptance_statistics": (),
        "tree_depths": (),
        "leapfrog_steps": (),
        "energies": (),
        "max_tree_depth": 0,
        "gradient_evaluations": 0,
        "log_density_evaluations": 0,
    }
    values.update(overrides)
    return HamiltonianChainStatistics(**values)


class StatisticsPropertyTests(unittest.TestCase):
    """Derived diagnostics with the degenerate inputs that give ``nan``."""

    def test_mean_tree_depth(self) -> None:
        """Depths 2 and 4 average to 3; static HMC (no depths) gives ``nan``."""
        self.assertEqual(statistics(tree_depths=(2, 4)).mean_tree_depth, 3.0)
        self.assertTrue(math.isnan(statistics().mean_tree_depth))

    def test_e_bfmi_degenerate_cases(self) -> None:
        """One energy has no increments; equal energies have zero variance."""
        self.assertTrue(math.isnan(statistics(energies=(1.0,)).e_bfmi))
        self.assertTrue(math.isnan(statistics(energies=(2.0, 2.0, 2.0)).e_bfmi))

    def test_e_bfmi_of_a_known_sequence(self) -> None:
        """Energies 0, 2, 0, 2: increments squared sum to 12, variance sum to 4.

        The mean is 1, the squared deviations are 1 each (sum 4), and the
        three increments have square 4 each (sum 12), so E-BFMI = 3.
        """
        self.assertEqual(statistics(energies=(0.0, 2.0, 0.0, 2.0)).e_bfmi, 3.0)


class LeapfrogUtilityTests(unittest.TestCase):
    """Refusals and one exact step of the public leapfrog integrator."""

    def test_one_step_of_the_harmonic_oscillator(self) -> None:
        """From (1, 0) with eps = 1 the map gives (1/2, -3/4), derived above."""
        x, p = leapfrog(oscillator_gradient, [1.0], [0.0], step_size=1.0, steps=1)
        self.assertEqual(x, (0.5,))
        self.assertEqual(p, (-0.75,))

    def test_mismatched_lengths(self) -> None:
        """A 1-vector position with a 2-vector momentum is refused."""
        with self.assertRaisesRegex(ValueError, "share a positive length"):
            leapfrog(oscillator_gradient, [1.0], [0.0, 0.0], step_size=1.0, steps=1)

    def test_gradient_must_be_callable(self) -> None:
        """A number is not a gradient."""
        with self.assertRaisesRegex(TypeError, "gradient must be callable"):
            leapfrog(3.0, [1.0], [0.0], step_size=1.0, steps=1)

    def test_gradient_must_be_finite_at_the_start(self) -> None:
        """A NaN gradient at the initial position is refused."""
        with self.assertRaisesRegex(ValueError, "not finite at the initial"):
            leapfrog(lambda x: [math.nan], [1.0], [0.0], step_size=1.0, steps=1)

    def test_gradient_must_stay_finite_during_integration(self) -> None:
        """A gradient that turns NaN beyond x = 5 is refused mid-integration.

        One step from 0 with momentum 10 and eps 1 lands at x = 10.
        """

        def edge(x) -> list[float]:
            """Return 0 for x < 5 and NaN otherwise."""
            return [0.0 if x[0] < 5.0 else math.nan]

        with self.assertRaisesRegex(ValueError, "became non-finite"):
            leapfrog(edge, [0.0], [10.0], step_size=1.0, steps=1)

    def test_energy_metric_must_match_the_dimension(self) -> None:
        """A 1 x 1 inverse metric for a 2-D state is refused."""
        with self.assertRaisesRegex(ValueError, "match the state dimension"):
            hamiltonian_energy(
                lambda x: 0.0, [0.0, 0.0], [0.0, 0.0], inverse_metric=[[1.0]]
            )


class InternalGuardTests(unittest.TestCase):
    """Private helpers whose guards the public entry points never trigger."""

    def test_metric_needs_a_positive_diagonal(self) -> None:
        """A zero or infinite diagonal entry of ``M^-1`` is refused."""
        for entry in (0.0, math.inf):
            with self.subTest(entry=entry):
                with self.assertRaisesRegex(ValueError, "positive diagonal"):
                    _Metric(((entry,),), dense=False)

    def test_a_step_needs_a_gradient(self) -> None:
        """A point without a cached gradient cannot be integrated."""
        target = _Target(oscillator, oscillator_gradient, 1e-6)
        metric = _Metric(((1.0,),), dense=False)
        with self.assertRaisesRegex(ValueError, "without a gradient"):
            _leapfrog_step(target, metric, _Point((0.0,), (0.0,), 0.0, None), 1.0)

    def test_target_start_refusals(self) -> None:
        """NaN density, infinite density and a NaN gradient at the start."""
        cases = (
            ("NaN at the initial", lambda x: math.nan, oscillator_gradient),
            ("must have a finite", lambda x: -math.inf, oscillator_gradient),
            ("gradient is not finite", oscillator, lambda x: [math.nan]),
        )
        for reason, density, gradient in cases:
            with self.subTest(reason=reason):
                target = _Target(density, gradient, 1e-6)
                with self.assertRaisesRegex(ValueError, reason):
                    target.start((1.0,))

    def test_dual_averaging_before_any_update_returns_the_start(self) -> None:
        """With no update the frozen step is exp(log eps) = the initial 0.25."""
        self.assertEqual(_DualAveraging(0.25, 0.8).final(), 0.25)

    def test_window_metric_needs_three_draws(self) -> None:
        """Two draws cannot give a covariance estimate."""
        self.assertIsNone(_window_metric([(0.0,), (1.0,)], dense=False))

    def test_log_add_exp_with_an_empty_first_term(self) -> None:
        """log(exp(-inf) + exp(3)) = 3, whichever side holds the -inf."""
        self.assertEqual(_log_add_exp(-math.inf, 3.0), 3.0)
        self.assertEqual(_log_add_exp(3.0, -math.inf), 3.0)


class SamplerArgumentTests(unittest.TestCase):
    """Argument checks of the two public samplers."""

    def run_sampler(self, initial=(0.0,), **overrides):
        """Run a tiny single-chain static HMC with overridable arguments."""
        options = {
            "gradient": oscillator_gradient,
            "draws": 3,
            "warmup": 0,
            "chains": 1,
            "seed": 1,
            "check_convergence": False,
        }
        options.update(overrides)
        return hamiltonian_monte_carlo(oscillator, list(initial), **options)

    def test_refusals(self) -> None:
        """Each invalid option is refused with its reason."""
        cases = (
            ("thin must be positive", ValueError, {"thin": 0}),
            ("initial must be non-empty", ValueError, {"initial": ()}),
            ("one initial point per chain", ValueError, {"initial": [[0.0], [0.0]]}),
            (
                "share a positive dimension",
                ValueError,
                {"initial": [[], []], "chains": 2},
            ),
            (
                "share a positive dimension",
                ValueError,
                {"initial": [[0.0, 0.0], [0.0]], "chains": 2},
            ),
            (
                "must match the state dimension",
                ValueError,
                {"initial_inverse_metric": ((1.0, 0.0), (0.0, 1.0))},
            ),
            ("gradient must be one of", TypeError, {"gradient": 5}),
            ("relative_step must be positive", ValueError, {"relative_step": 0.0}),
        )
        for reason, error, options in cases:
            with self.subTest(reason=reason, options=options):
                with self.assertRaisesRegex(error, reason):
                    self.run_sampler(**options)

    def test_diag_and_dense_initial_metrics(self) -> None:
        """A valid ``M^-1`` is accepted by both metric kinds and used as given.

        With no warm-up the frozen metric is the starting one, so the reported
        ``inverse_metric`` is ``((4.0,),)`` for either kind in one dimension.
        """
        for kind in ("diag", "dense"):
            with self.subTest(metric=kind):
                result = self.run_sampler(
                    metric=kind, initial_inverse_metric=((4.0,),), step_size=0.1
                )
                self.assertEqual(result.statistics[0].inverse_metric, ((4.0,),))

    def test_statistics_must_match_the_chains(self) -> None:
        """A result with one chain and no statistics records is refused."""
        result = self.run_sampler()
        with self.assertRaisesRegex(ValueError, "one statistics record per chain"):
            HamiltonianResult(result.mcmc, ())


class WarmupAndThinningTests(unittest.TestCase):
    """Warm-up with a fixed step, thinning and the step-size heuristic."""

    def test_fixed_step_warmup_with_metric_windows(self) -> None:
        """Without step-size adaptation the step stays exactly 0.5.

        Twenty warm-up iterations contain one metric window, after which the
        metric changes but the fixed step is untouched.
        """
        result = hamiltonian_monte_carlo(
            oscillator,
            [0.0],
            gradient=oscillator_gradient,
            draws=3,
            warmup=20,
            chains=1,
            leapfrog_steps=4,
            step_size=0.5,
            adapt_step_size=False,
            seed=3,
            check_convergence=False,
        )
        self.assertEqual(result.statistics[0].step_size, 0.5)
        self.assertEqual(len(result.mcmc.chains[0].samples), 3)

    def test_thinning_keeps_every_other_state(self) -> None:
        """Four draws with thin = 2 runs 8 transitions and keeps 4 draws."""
        result = hamiltonian_monte_carlo(
            oscillator,
            [0.0],
            gradient=oscillator_gradient,
            draws=4,
            warmup=0,
            chains=1,
            thin=2,
            step_size=0.2,
            adapt_step_size=False,
            seed=5,
            check_convergence=False,
        )
        self.assertEqual(len(result.mcmc.chains[0].samples), 4)
        self.assertEqual(len(result.statistics[0].acceptance_statistics), 8)

    def test_flat_density_doubles_the_step_to_the_bound(self) -> None:
        """No energy error anywhere: eps = 1 doubles 33 times, 2**33 < 1e10."""
        result = hamiltonian_monte_carlo(
            lambda x: 0.0,
            [0.0],
            gradient=lambda x: [0.0],
            draws=2,
            warmup=0,
            chains=1,
            leapfrog_steps=1,
            seed=2,
            check_convergence=False,
        )
        self.assertEqual(result.statistics[0].step_size, 2.0**33)


class DivergenceTests(unittest.TestCase):
    """Leaving the support is a divergence, not a crash."""

    def test_nuts_leaving_the_support_is_divergent(self) -> None:
        """Uniform density on (-1, 1) with step 5: most first steps leave it.

        A leaf outside the support has joint density -inf, so its acceptance
        contribution is exactly 0 and the transition is flagged divergent.
        """

        def uniform(x) -> float:
            """Return 0 inside (-1, 1) and -inf outside."""
            return 0.0 if abs(x[0]) < 1.0 else -math.inf

        for variant in ("multinomial", "slice"):
            with self.subTest(variant=variant):
                result = no_u_turn_sampler(
                    uniform,
                    [0.0],
                    gradient=lambda x: [0.0],
                    draws=40,
                    warmup=0,
                    chains=1,
                    step_size=5.0,
                    adapt_step_size=False,
                    seed=4,
                    variant=variant,
                    check_convergence=False,
                )
                record = result.statistics[0]
                self.assertGreater(record.divergences, 0)
                self.assertTrue(
                    all(0.0 <= a <= 1.0 for a in record.acceptance_statistics)
                )
                for draw in result.mcmc.chains[0].samples:
                    self.assertLess(abs(draw[0]), 1.0)


if __name__ == "__main__":
    unittest.main()
