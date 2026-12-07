"""Boundary tests for the guard branches of ``uq.surrogates.gp_bayes``.

Refusals are asserted by exception type and a fragment of the message that
names the reason. Positive cases use values that follow from a closed form:
the mixture CDF of two normal components with a degenerate one is
``(1 + Phi(-0.5)) / 2`` with ``Phi(z) = erfc(-z / sqrt 2) / 2``; the extra
predictive variance of a Student-t process for a new noisy observation is
``output_scale^2 * variance_scaling * (nugget + exp(theta_noise))``; a Laplace
fit limited to one Newton step must report ``converged = False``.
"""

from __future__ import annotations

import math
import unittest

from uncertis.uq.surrogates import fit_gaussian_process
from uncertis.uq.surrogates.gp_bayes import (
    BayesianGPPrediction,
    BayesianGPRegression,
    GPHyperPrior,
    _ClassifierObjective,
    _error_flags,
    default_hyper_prior,
    fit_bayesian_gp,
    fit_laplace_gp_classifier,
    fit_student_t_process,
    gp_predictive_moments,
    gp_sobol_posterior,
    student_t_process_log_marginal_likelihood,
    validate_emulator_moments,
    validate_gp_emulator,
)

_POINTS = [(i / 6.0,) for i in range(7)]
_VALUES = [math.sin(6.0 * p[0]) + 0.5 * p[0] for p in _POINTS]
_LABELS = [0, 0, 0, 1, 1, 1, 1]


class InputGuardTests(unittest.TestCase):
    """Refusals of the shared input checks of the Bayesian GP fit."""

    def test_fewer_than_three_observations_are_refused(self) -> None:
        """Standardizing needs a variance estimate from at least three values."""
        with self.assertRaisesRegex(ValueError, "at least three observations"):
            fit_bayesian_gp(_POINTS[:2], _VALUES[:2])

    def test_empty_input_vectors_are_refused(self) -> None:
        """Zero-dimensional points carry no length scale."""
        with self.assertRaisesRegex(ValueError, "non-empty vectors"):
            fit_bayesian_gp([(), (), ()], _VALUES[:3])

    def test_ragged_points_are_refused(self) -> None:
        """All points must have the dimension of the first."""
        with self.assertRaisesRegex(ValueError, "same dimension"):
            fit_bayesian_gp([(0.0,), (1.0, 0.0), (2.0,)], _VALUES[:3])


class HyperPriorGuardTests(unittest.TestCase):
    """Validation of the hyperparameter prior."""

    def test_mean_and_sd_vectors_must_pair_up(self) -> None:
        """Two length-scale means with one sd cannot describe one prior."""
        with self.assertRaisesRegex(ValueError, "one mean and sd per input"):
            GPHyperPrior(0.0, 1.0, (0.0, 0.0), (1.0,), 0.0, 1.0)

    def test_non_finite_parameters_are_refused(self) -> None:
        """A nan prior mean is not a prior."""
        with self.assertRaisesRegex(ValueError, "must be finite"):
            GPHyperPrior(math.nan, 1.0, (0.0,), (1.0,), 0.0, 1.0)

    def test_log_density_needs_a_matching_theta(self) -> None:
        """A one-input prior has three parameters; two are refused."""
        prior = default_hyper_prior(_POINTS)
        with self.assertRaisesRegex(ValueError, "theta must have length 3"):
            prior.log_density((0.0, 0.0))

    def test_log_density_of_the_prior_mean_is_the_gaussian_peak(self) -> None:
        """At the prior mean each factor is -log(sd) - log(2 pi) / 2.

        The relative tolerance 1e-12 covers the rounding of ``math.log``.
        """
        prior = GPHyperPrior(0.0, 2.0, (1.0,), (0.5,), -3.0, 4.0)
        expected = sum(
            -math.log(s) - 0.5 * math.log(2.0 * math.pi) for s in (2.0, 0.5, 4.0)
        )
        got = prior.log_density((0.0, 1.0, -3.0))
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)

    def test_default_prior_refuses_non_positive_scales(self) -> None:
        """A zero length fraction is refused."""
        with self.assertRaisesRegex(ValueError, "must be positive"):
            default_hyper_prior(_POINTS, length_fraction=0.0)

    def test_default_prior_needs_two_points(self) -> None:
        """One point has no spread to scale the length prior."""
        with self.assertRaisesRegex(ValueError, "at least two non-empty points"):
            default_hyper_prior([(0.0,)])


class PredictiveGuardTests(unittest.TestCase):
    """Refusals and the degenerate-component CDF of the Bayesian predictive."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit a small Bayesian GP with a fixed seed."""
        cls.bayes = fit_bayesian_gp(_POINTS, _VALUES, draws=6, warmup=3, seed=1)

    def test_prediction_needs_the_training_dimension(self) -> None:
        """A two-dimensional query on a one-dimensional fit is refused."""
        with self.assertRaisesRegex(ValueError, "training input dimension"):
            self.bayes.predict((0.1, 0.2))

    def test_quantile_probability_must_be_inside_the_unit_interval(self) -> None:
        """Probability one has no finite quantile."""
        with self.assertRaisesRegex(ValueError, "probability must be in"):
            self.bayes.predictive_quantile((0.1,), 1.0)

    def test_interval_level_must_be_inside_the_unit_interval(self) -> None:
        """Level 1.5 is not a credible level."""
        with self.assertRaisesRegex(ValueError, "level must be in"):
            self.bayes.predictive_interval((0.1,), 1.5)

    def test_degenerate_component_is_a_step_function(self) -> None:
        """Components N(0, 0) and N(1, 1) at value 0.5.

        The first contributes the step 1 (0.5 >= 0), the second
        Phi(-0.5) = erfc(0.5 / sqrt 2) / 2, so the mixture CDF is their mean.
        At -1.0 the step is 0 and the second gives Phi(-2), so the CDF is
        Phi(-2) / 2 = erfc(2 / sqrt 2) / 4.
        """
        prediction = BayesianGPPrediction(0.5, 0.5, 0.5, 0.25, (0.0, 1.0), (0.0, 1.0))
        expected = 0.5 * (1.0 + 0.5 * math.erfc(0.5 / math.sqrt(2.0)))
        got = BayesianGPRegression._cdf(prediction, 0.5)
        self.assertAlmostEqual(got / expected, 1.0, delta=1e-12)
        below = 0.5 * 0.5 * math.erfc(2.0 / math.sqrt(2.0))
        got_below = BayesianGPRegression._cdf(prediction, -1.0)
        self.assertAlmostEqual(got_below / below, 1.0, delta=1e-12)


class EmulatorValidationGuardTests(unittest.TestCase):
    """Refusals of the emulator validation helpers."""

    def test_covariance_must_be_square(self) -> None:
        """A ragged covariance is refused before any factorization."""
        with self.assertRaisesRegex(ValueError, "covariance must be square"):
            validate_emulator_moments([1.0, 2.0], [1.0, 2.0], [[1.0, 0.0], [0.0]])

    def test_predictive_variances_must_be_positive(self) -> None:
        """A zero diagonal entry cannot standardize a residual."""
        with self.assertRaisesRegex(ValueError, "variances must be positive"):
            validate_emulator_moments([1.0, 2.0], [1.0, 2.0], [[0.0, 0.0], [0.0, 1.0]])

    def test_no_errors_means_no_flags(self) -> None:
        """An empty error list raises no flag."""
        self.assertEqual(_error_flags("individual", []), [])

    def test_gp_moments_need_points_of_the_training_dimension(self) -> None:
        """An empty list and a two-dimensional point are both refused."""
        gp = fit_gaussian_process(_POINTS, _VALUES)
        with self.assertRaisesRegex(ValueError, "training dimension"):
            gp_predictive_moments(gp, [])
        with self.assertRaisesRegex(ValueError, "training dimension"):
            gp_predictive_moments(gp, [(0.1, 0.2)])

    def test_validation_needs_one_value_per_point(self) -> None:
        """One point with two held-out values cannot be paired."""
        gp = fit_gaussian_process(_POINTS, _VALUES)
        with self.assertRaisesRegex(ValueError, "same length"):
            validate_gp_emulator(gp, [(0.1,)], [1.0, 2.0])


class SobolPosteriorGuardTests(unittest.TestCase):
    """Refusals of the emulator Sobol study."""

    def test_sample_sizes_and_jitter_are_checked(self) -> None:
        """Too few base samples and a non-positive jitter are refused."""
        gp = fit_gaussian_process(_POINTS, _VALUES)
        with self.assertRaisesRegex(ValueError, "base_samples must be >= 8"):
            gp_sobol_posterior(gp, [0.0], [1.0], base_samples=4)
        with self.assertRaisesRegex(ValueError, "relative_jitter must be positive"):
            gp_sobol_posterior(gp, [0.0], [1.0], relative_jitter=0.0)


class LaplaceClassifierGuardTests(unittest.TestCase):
    """Refusals and the non-convergence report of the Laplace classifier."""

    def test_one_newton_step_is_reported_as_not_converged(self) -> None:
        """With max_iterations = 1 the mode is not found and the flag says so."""
        classifier = fit_laplace_gp_classifier(_POINTS, _LABELS, max_iterations=1)
        self.assertFalse(classifier.converged)
        self.assertEqual(classifier.newton_iterations, 1)

    def test_enough_iterations_converge(self) -> None:
        """The same data with the default budget converges."""
        classifier = fit_laplace_gp_classifier(_POINTS, _LABELS)
        self.assertTrue(classifier.converged)

    def test_positive_options_are_required(self) -> None:
        """A zero nugget, a zero iteration budget, and bad scales are refused."""
        with self.assertRaisesRegex(ValueError, "must be positive"):
            fit_laplace_gp_classifier(_POINTS, _LABELS, nugget=0.0)
        with self.assertRaisesRegex(ValueError, "max_iterations must be at least 1"):
            fit_laplace_gp_classifier(_POINTS, _LABELS, max_iterations=0)
        with self.assertRaisesRegex(ValueError, "one per input"):
            fit_laplace_gp_classifier(_POINTS, _LABELS, length_scales=(1.0, 2.0))

    def test_singular_kernel_gives_an_infinite_objective(self) -> None:
        """exp(40) scales on a 1e-300 nugget make the Newton system singular.

        The hyperparameter search must see ``inf`` (never a smaller finite
        value) so that it moves away from such a point.
        """
        objective = _ClassifierObjective(
            "squared_exponential",
            tuple(_POINTS),
            [2.0 * label - 1.0 for label in _LABELS],
            1,
            1e-300,
            1e-10,
            100,
        )
        self.assertEqual(objective((40.0, 40.0)), math.inf)
        self.assertTrue(math.isfinite(objective((0.0, 0.0))))


class StudentTProcessGuardTests(unittest.TestCase):
    """Refusals and noise handling of the Student-t process."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit a Student-t process with given hyperparameters."""
        cls.theta = (0.0, math.log(0.3), math.log(0.01))
        cls.process = fit_student_t_process(
            _POINTS, _VALUES, nu=5.0, log_parameters=cls.theta, nugget=1e-8
        )

    def test_length_scales_and_variances_are_checked(self) -> None:
        """Wrong scale count and zero signal variance are refused."""
        with self.assertRaisesRegex(ValueError, "one per input"):
            student_t_process_log_marginal_likelihood(
                _POINTS, _VALUES, nu=5.0, signal_variance=1.0,
                length_scales=(1.0, 2.0), noise_variance=0.1,
            )  # fmt: skip
        with self.assertRaisesRegex(ValueError, "must be positive"):
            student_t_process_log_marginal_likelihood(
                _POINTS, _VALUES, nu=5.0, signal_variance=0.0,
                length_scales=(1.0,), noise_variance=0.1,
            )  # fmt: skip

    def test_prediction_needs_the_training_dimension(self) -> None:
        """A two-dimensional query on a one-dimensional process is refused."""
        with self.assertRaisesRegex(ValueError, "training input dimension"):
            self.process.predict_with_variance((0.1, 0.2))

    def test_noisy_prediction_adds_the_noise_term_to_the_variance(self) -> None:
        """The increment is output_scale^2 * variance_scaling * (nugget + 0.01)."""
        plain = self.process.predict_with_variance((0.3,))
        noisy = self.process.predict_with_variance((0.3,), include_noise=True)
        self.assertEqual(plain[0], noisy[0])
        expected = (
            self.process.output_scale**2
            * self.process.variance_scaling()
            * (1e-8 + 0.01)
        )
        self.assertAlmostEqual((noisy[1] - plain[1]) / expected, 1.0, delta=1e-9)

    def test_interval_level_must_be_inside_the_unit_interval(self) -> None:
        """Level one is not a credible level."""
        with self.assertRaisesRegex(ValueError, "level must be in"):
            self.process.predictive_interval((0.3,), level=1.0)


if __name__ == "__main__":
    unittest.main()
