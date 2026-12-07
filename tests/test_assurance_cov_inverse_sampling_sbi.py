"""Guard branches of the simulation-based inference workflow.

Refusals are checked for exception type and the reason in the message. Expected
values come from closed forms: a flat log density on ``[0, 2]`` normalizes to
the constant ``1/2``, a constant denoiser whose value is a fixed point has a
zero gap between successive evaluation points, and the Gaussian
linear-Gaussian case with ``sigma = 2`` and ``tau = 1`` has posterior
precision ``1 + 1/4`` given the first observation alone, so the posterior
mean is ``y_1 / 5`` and the variance ``4/5``.

References:
    [EQ-INV-SBI-001], [EQ-INV-SBI-002], [EQ-INV-SBI-003], [EQ-INV-SBI-004],
    [EQ-INV-SBI-007], [EQ-INV-SBI-008], [REF-WOOD-2010],
    [REF-PRITCHARD-ETAL-1999].

"""

from __future__ import annotations

import math
import random
import unittest
from types import SimpleNamespace
from unittest import mock

from uncertis.core.random_streams import RandomStream
from uncertis.inverse.sampling import sbi
from uncertis.inverse.sampling.sbi import (
    BimodalConfig,
    GridDensity,
    LinearGaussianDiffusionProblem,
    SimulationFailure,
    SimulatorContract,
    WorkLedger,
    abc_tolerance_study,
    draw_dataset,
    fit_summary_ood_detector,
    linear_gaussian_case,
    linear_gaussian_contract,
    make_splits,
    plug_and_play_proximal_gradient,
    run_abc_rejection,
    run_bimodal_comparison,
    simulate_summary,
    synthetic_likelihood_grid,
    train_nre,
)


def prior_sampler(rng: random.Random) -> tuple[float, ...]:
    """Draw a standard normal parameter."""
    return (rng.gauss(0.0, 1.0),)


def log_prior(theta: tuple[float, ...]) -> float:
    """Return the standard normal log density up to a constant."""
    return -0.5 * theta[0] ** 2


def noisy_identity(theta: tuple[float, ...], rng: random.Random) -> tuple[float, ...]:
    """Return the parameter plus noise of standard deviation 0.1."""
    return (theta[0] + rng.gauss(0.0, 0.1),)


def always_nan(theta: tuple[float, ...], rng: random.Random) -> tuple[float, ...]:
    """Return a non-finite output on every call."""
    return (math.nan,)


def divide_by_zero(theta: tuple[float, ...], rng: random.Random) -> tuple[float, ...]:
    """Raise an arithmetic error on every call."""
    raise ZeroDivisionError("denominator vanished")


SCALAR = SimulatorContract(prior_sampler, noisy_identity, None, log_prior, "scalar")


def tiny_config(**overrides: object) -> BimodalConfig:
    """Return the smallest valid configuration, with the given overrides."""
    settings: dict[str, object] = {
        "n_train": 30,
        "n_validation": 2,
        "n_test": 2,
        "n_sbc": 2,
        "sbc_draws": 1,
        "eval_draws": 2,
        "abc_simulations": 20,
        "nre_grid_points": 3,
        "npe_iterations": 5,
        "nre_iterations": 5,
        "fm_iterations": 3,
    }
    settings.update(overrides)
    return BimodalConfig(**settings)  # type: ignore[arg-type]


class ContractAndSimulationGuards(unittest.TestCase):
    """Validation of the contract, one simulation and the dataset draws."""

    def test_log_prior_must_be_callable_or_none(self) -> None:
        """A number is not a log-prior."""
        with self.assertRaisesRegex(TypeError, "log_prior must be callable"):
            SimulatorContract(prior_sampler, noisy_identity, None, 3.0)  # type: ignore[arg-type]

    def test_arithmetic_error_is_a_counted_simulation_failure(self) -> None:
        """A simulator that divides by zero is one call and one failure."""
        contract = SimulatorContract(prior_sampler, divide_by_zero)
        ledger = WorkLedger()
        with self.assertRaisesRegex(SimulationFailure, "ZeroDivisionError"):
            simulate_summary(contract, (0.0,), random.Random(1), ledger)
        self.assertEqual((ledger.simulator_calls, ledger.failures), (1, 1))

    def test_count_must_be_positive(self) -> None:
        """Zero pairs are refused."""
        with self.assertRaisesRegex(ValueError, "count must be positive"):
            draw_dataset(SCALAR, 0, RandomStream(1))

    def test_failure_fraction_must_lie_in_zero_one(self) -> None:
        """The bound is a half-open interval ``[0, 1)``."""
        for fraction in (1.0, -0.1):
            with self.subTest(fraction=fraction):
                with self.assertRaisesRegex(ValueError, "max_failure_fraction"):
                    draw_dataset(
                        SCALAR, 3, RandomStream(1), max_failure_fraction=fraction
                    )

    def test_discard_policy_gives_up_after_fifty_attempts(self) -> None:
        """A simulator that never succeeds is retried 50 times for the first pair.

        The ledger shows 50 simulator calls and 50 failures before the refusal,
        so no pair is silently dropped.
        """
        contract = SimulatorContract(prior_sampler, always_nan)
        ledger = WorkLedger()
        with self.assertRaisesRegex(ValueError, "pair 0 failed 50 times"):
            draw_dataset(
                contract,
                2,
                RandomStream(1),
                failure_policy="discard",
                ledger=ledger,
            )
        self.assertEqual((ledger.simulator_calls, ledger.failures), (50, 50))

    def test_training_split_needs_two_pairs(self) -> None:
        """A single training pair cannot define a covariance."""
        with self.assertRaisesRegex(ValueError, "train must be at least 2"):
            make_splits(SCALAR, train=1, validation=1, test=1, seed=1)


class SyntheticGridGuards(unittest.TestCase):
    """Grid posteriors from the synthetic likelihood and the density table."""

    def test_grid_must_increase_strictly(self) -> None:
        """Two points, or a repeated point, are not a usable grid."""
        for grid in ((0.0, 1.0), (0.0, 1.0, 1.0)):
            with self.subTest(grid=grid):
                with self.assertRaisesRegex(ValueError, "at least three strictly"):
                    synthetic_likelihood_grid(
                        SCALAR, (0.0,), grid, simulations=5, seed=1
                    )

    def test_zero_prior_points_carry_no_mass(self) -> None:
        """The prior vanishes left of zero, so the first grid density is zero.

        A single replicate has no variance estimate. The trapezoidal integral
        of the normalized table is one (tolerance 1e-12, rounding only).
        """
        contract = SimulatorContract(
            prior_sampler,
            noisy_identity,
            None,
            lambda theta: 0.0 if theta[0] >= 0.0 else -math.inf,
        )
        result = synthetic_likelihood_grid(
            contract, (0.0,), (-1.0, 0.0, 1.0), simulations=5, seed=1
        )
        self.assertEqual(result.status, "ok")
        self.assertEqual(result.density[0], 0.0)
        self.assertIsNone(result.mean_log_likelihood_variance)
        integral = sum(
            0.5 * (result.density[i] + result.density[i + 1]) for i in range(2)
        )
        self.assertAlmostEqual(integral, 1.0, delta=1e-12)

    def test_replicates_give_a_variance_estimate(self) -> None:
        """Two replicates per point define a finite non-negative variance."""
        result = synthetic_likelihood_grid(
            SCALAR, (0.0,), (-1.0, 0.0, 1.0), simulations=5, replicates=2, seed=1
        )
        variance = result.mean_log_likelihood_variance
        assert variance is not None
        self.assertGreaterEqual(variance, 0.0)

    def test_singular_covariance_gives_no_density(self) -> None:
        """Two simulations of a two-component summary cannot fill a covariance."""
        contract = SimulatorContract(
            prior_sampler,
            lambda theta, rng: (theta[0] + rng.gauss(0, 0.1), theta[0]),
            None,
            log_prior,
        )
        result = synthetic_likelihood_grid(
            contract, (0.0, 0.0), (-1.0, 0.0, 1.0), simulations=2, seed=1
        )
        self.assertEqual(result.status, "singular_covariance")
        self.assertEqual(result.singular_points, (0, 1, 2))
        self.assertEqual(result.density, ())
        self.assertTrue(math.isnan(result.mean))

    def test_prior_vanishing_everywhere_is_refused(self) -> None:
        """Every grid point has prior ``-inf``, so nothing can be normalized."""
        contract = SimulatorContract(
            prior_sampler, noisy_identity, None, lambda theta: -math.inf
        )
        with self.assertRaisesRegex(ValueError, "prior vanishes on the whole grid"):
            synthetic_likelihood_grid(
                contract, (0.0,), (-1.0, 0.0, 1.0), simulations=5, seed=1
            )

    def test_density_table_refuses_infinite_peak_and_zero_mass(self) -> None:
        """An infinite log value or a degenerate grid cannot be normalized."""
        with self.assertRaisesRegex(ValueError, "vanishes or is not finite"):
            GridDensity.from_log((0.0, 1.0), (math.inf, 0.0))
        with self.assertRaisesRegex(ValueError, "zero mass"):
            GridDensity.from_log((0.0, 0.0), (0.0, 0.0))

    def test_log_density_is_minus_infinity_off_the_grid(self) -> None:
        """A flat log density on ``[0, 2]`` is ``1/2`` inside, ``-inf`` outside."""
        table = GridDensity.from_log((0.0, 1.0, 2.0), (0.0, 0.0, 0.0))
        self.assertEqual(table.log_density_at(-0.1), -math.inf)
        self.assertEqual(table.log_density_at(2.1), -math.inf)
        self.assertAlmostEqual(table.log_density_at(1.0), math.log(0.5), delta=1e-15)


class TrainingStatusGuards(unittest.TestCase):
    """The classification of training outcomes."""

    def test_infinite_loss_is_classified_as_nonfinite(self) -> None:
        """A fitted ratio with an infinite or nan recorded loss is flagged.

        The library fit is replaced by a record carrying the loss values, to
        test the classification alone; a real fit refuses to return one.
        """
        for initial, final in ((math.inf, 1.0), (1.0, math.nan)):
            with self.subTest(initial=initial, final=final):
                fit = SimpleNamespace(initial_loss=initial, final_loss=final)
                with mock.patch.object(sbi, "fit_ratio_estimator", return_value=fit):
                    trained = train_nre(SCALAR, 5, iterations=1, seed=1)
                self.assertEqual(trained.status, "nonfinite_loss")
                self.assertIs(trained.model, fit)


class ABCStudyGuards(unittest.TestCase):
    """The linear-Gaussian case and the tolerance study."""

    def test_summary_names_are_validated(self) -> None:
        """Only ``mean`` and ``first`` have an exact summary posterior."""
        case = linear_gaussian_case()
        with self.assertRaisesRegex(ValueError, "'mean' or 'first'"):
            case.exact_for_summary("full")
        with self.assertRaisesRegex(ValueError, "'mean' or 'first'"):
            case.observed_summary("full")
        with self.assertRaisesRegex(ValueError, "'mean', 'first' or 'full'"):
            linear_gaussian_contract(case, "median")

    def test_first_observation_posterior(self) -> None:
        """With ``sigma = 2`` and ``tau = 1``: mean ``y_1/5`` and variance ``4/5``."""
        case = linear_gaussian_case(noise_sd=2.0, prior_sd=1.0)
        mean, variance = case.exact_for_summary("first")
        self.assertAlmostEqual(mean, case.observed[0] / 5.0, delta=1e-12)
        self.assertAlmostEqual(variance, 0.8, delta=1e-12)
        self.assertEqual(case.observed_summary("first"), (case.observed[0],))

    def test_case_needs_two_observations_and_positive_scales(self) -> None:
        """One observation, or a zero scale, is refused."""
        for kwargs in ({"n_obs": 1}, {"noise_sd": 0.0}, {"prior_sd": 0.0}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaisesRegex(ValueError, "need n_obs >= 2"):
                    linear_gaussian_case(**kwargs)

    def test_seeds_must_be_non_negative_integers(self) -> None:
        """An empty seed list and a negative seed are refused."""
        for seeds in ((), (-1,)):
            with self.subTest(seeds=seeds):
                with self.assertRaisesRegex(ValueError, "seeds must be non-empty"):
                    abc_tolerance_study(seeds=seeds)

    def test_a_tolerance_that_accepts_nothing_stops_the_study(self) -> None:
        """A tolerance of 1e-9 accepts no draw within the budget."""
        with self.assertRaisesRegex(ValueError, "zero_acceptance at tolerance"):
            abc_tolerance_study(
                tolerances=(1e-9,), seeds=(1,), draws=10, summaries=("mean",)
            )

    def test_zero_acceptance_is_reported_not_raised(self) -> None:
        """The rejection wrapper returns a status when the budget is exhausted."""
        outcome = run_abc_rejection(
            SCALAR, (5.0,), draws=3, tolerance=1e-9, max_simulations=20, seed=1
        )
        self.assertEqual(outcome.status, "zero_acceptance")
        self.assertEqual((outcome.accepted, outcome.simulations), (0, 20))


class BimodalComparisonFailures(unittest.TestCase):
    """The configuration checks and failed networks in the comparison."""

    def test_configuration_sizes_are_validated(self) -> None:
        """Each size bound of the configuration is enforced."""
        for kwargs in (
            {"n_sbc": 1},
            {"sbc_draws": 0},
            {"eval_draws": 1},
            {"abc_simulations": 19},
            {"nre_grid_points": 2},
            {"noise_sd": 0.0},
            {"half_width": 0.0},
            {"mode_radius": 0.0},
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    BimodalConfig(**kwargs)  # type: ignore[arg-type]

    def test_networks_that_fail_are_reported_without_metrics(self) -> None:
        """Zero iterations (and zero-width layers) fail; the other rows remain.

        The three learned methods report status ``failed`` with no metrics and
        the note that training failed, the out-of-distribution summary has no
        network value, and the exact, ABC and prior rows still carry metrics.
        """
        config = tiny_config(
            npe_iterations=0,
            nre_iterations=0,
            include_flow_matching=True,
            fm_hidden=(0,),
        )
        result = run_bimodal_comparison(config)
        self.assertEqual(
            result.training_status, {"npe": "failed", "nre": "failed", "fm": "failed"}
        )
        self.assertIsNone(result.ood.npe_at_ood)
        by_method = {report.method: report for report in result.reports}
        for name in ("npe", "nre", "fm"):
            with self.subTest(method=name):
                report = by_method[name]
                self.assertEqual(report.status, "failed")
                self.assertIsNone(report.mean_abs_error)
                self.assertEqual(report.notes, "training failed; no metrics")
        self.assertIsNotNone(by_method["abc"].mean_abs_error)
        self.assertIsNotNone(by_method["exact"].mean_abs_error)

    def test_one_failed_network_leaves_the_others_trained(self) -> None:
        """Only the failing method is reported as failed."""
        cases = (
            ({"npe_iterations": 0}, {"npe": "failed", "nre": "ok"}),
            ({"nre_iterations": 0}, {"npe": "ok", "nre": "failed"}),
        )
        for overrides, expected in cases:
            with self.subTest(overrides=overrides):
                result = run_bimodal_comparison(tiny_config(**overrides))
                self.assertEqual(result.training_status, expected)


class OODDetectorGuards(unittest.TestCase):
    """Fitting the Mahalanobis detector from training summaries."""

    def test_summaries_need_one_nonzero_width(self) -> None:
        """No summaries, or summaries of different widths, are refused."""
        for rows in ([], [(1.0,), (1.0, 2.0), (3.0,)]):
            with self.subTest(rows=rows):
                with self.assertRaisesRegex(ValueError, "non-empty with one width"):
                    fit_summary_ood_detector(rows)

    def test_collinear_summaries_have_a_singular_covariance(self) -> None:
        """Rows on the line ``y = 2 x`` give a rank-one covariance."""
        rows = [(float(k), 2.0 * k) for k in range(1, 5)]
        with self.assertRaisesRegex(ValueError, "covariance is singular"):
            fit_summary_ood_detector(rows)


class PlugAndPlayGuards(unittest.TestCase):
    """Argument checks of the plug-and-play proximal gradient."""

    OPERATOR = [[1.0]]

    @staticmethod
    def identity(v: tuple[float, ...], step: float) -> tuple[float, ...]:
        """Return the input point unchanged."""
        return v

    def test_arguments_are_validated(self) -> None:
        """Each refusal names its reason."""
        cases = (
            (TypeError, "denoiser must be callable", [[1.0]], [1.0], 3, {}),
            (ValueError, "data length must match", [[1.0]], [1.0, 2.0], None, {}),
            (ValueError, "operator must be non-zero", [[0.0]], [1.0], None, {}),
            (ValueError, "step must be positive", [[1.0]], [1.0], None, {"step": -1.0}),
            (
                ValueError,
                "max_iterations must be positive",
                [[1.0]],
                [1.0],
                None,
                {"max_iterations": 0},
            ),
            (
                ValueError,
                "tolerance non-negative",
                [[1.0]],
                [1.0],
                None,
                {"tolerance": -1.0},
            ),
            (
                ValueError,
                "column count",
                [[1.0]],
                [1.0],
                None,
                {"initial": [0.0, 0.0]},
            ),
        )
        for error, reason, operator, data, denoiser, kwargs in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(error, reason):
                    plug_and_play_proximal_gradient(
                        operator,
                        data,
                        self.identity if denoiser is None else denoiser,
                        **kwargs,
                    )

    def test_repeated_evaluation_point_has_zero_gap(self) -> None:
        """A denoiser returning the constant 1 for ``A = [[1]]``, ``b = [0]``.

        The first point is 0 and the output 1; the second point is
        ``1 - 1 * (1 - 0) = 0`` again, so the gap between successive points is
        zero and no Lipschitz ratio is formed (the bound stays 0). The third
        output equals the second, so the iteration stops on the tolerance.
        """
        result = plug_and_play_proximal_gradient(
            self.OPERATOR,
            [0.0],
            lambda v, step: (1.0,),
            tolerance=0.0,
            max_iterations=10,
        )
        self.assertEqual(result.stop_reason, "tolerance")
        self.assertEqual(result.solution, (1.0,))
        self.assertEqual(result.lipschitz_lower_bound, 0.0)


class DiffusionProblemGuards(unittest.TestCase):
    """Shape checks of the linear-Gaussian diffusion problem."""

    def test_forward_and_noise_must_agree_with_the_observation(self) -> None:
        """A one-row forward map with a two-component observation is refused."""
        one = [[1.0]]
        with self.assertRaisesRegex(ValueError, "disagree in m"):
            LinearGaussianDiffusionProblem((0.0,), one, one, one, (0.0, 1.0))


if __name__ == "__main__":
    unittest.main()
