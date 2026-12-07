"""Guard branches of the linear and generalized linear mixed models.

Refusals are driven through the public routines and checked for the exception
type and for a fragment of the message that names the reason. Value-returning
guards use independent facts:

* with ``denominator_df="asymptotic"`` no Satterthwaite quantities exist, so a
  contrast has infinite degrees of freedom and its p-value is the normal one,
  ``2 * (1 - Phi(|t|))``, computed here from ``math.erfc``;
* the Satterthwaite degrees of freedom ``2 V^2 / (g' A g)`` of the small
  helper are evaluated by hand for ``V = 3``, ``g = (1)``, ``A = (2)``, which
  gives ``2 * 9 / 2 = 9``;
* a generalized mixed model with every variance parameter equal to zero has no
  random effect left, so its Laplace deviance is the Bernoulli
  ``-2 sum(y eta - log(1 + exp(eta)))`` at the given fixed effects.
"""

from __future__ import annotations

import math
import random
import unittest
import warnings

from uncertis.stats.inference import (
    fit_generalized_linear_mixed_model,
    fit_linear_mixed_model,
    glmm_deviance,
    mixed_model_likelihood_ratio_test,
    random_effect,
)
from uncertis.stats.inference.regression import mixed_models
from uncertis.stats.inference.regression.mixed_models import (
    MixedModelConvergenceWarning,
)


def _linear_data(groups: int = 5, per_group: int = 4, seed: int = 3):
    """Return group labels, design rows and a response for a random intercept."""
    rng = random.Random(seed)
    labels, rows, response = [], [], []
    for i in range(groups):
        effect = rng.gauss(0.0, 1.0)
        for j in range(per_group):
            labels.append(i)
            rows.append((1.0, float(j)))
            response.append(2.0 + 0.5 * j + effect + rng.gauss(0.0, 0.5))
    return labels, rows, response


def _binary_data(groups: int = 6, per_group: int = 5, seed: int = 11):
    """Return labels, design rows and a 0/1 response of a logistic intercept model."""
    rng = random.Random(seed)
    labels, rows, response = [], [], []
    for i in range(groups):
        effect = rng.gauss(0.0, 1.0)
        for _ in range(per_group):
            value = rng.uniform(-1.0, 1.0)
            probability = 1.0 / (1.0 + math.exp(-(-0.3 + value + effect)))
            labels.append(i)
            rows.append((1.0, value))
            response.append(1.0 if rng.random() < probability else 0.0)
    return labels, rows, response


class RandomEffectTermGuardTest(unittest.TestCase):
    """Validation of the grouping factor and of the term length."""

    def test_empty_grouping_factor_is_refused(self) -> None:
        """A term needs at least one observation."""
        with self.assertRaisesRegex(ValueError, "groups must not be empty"):
            random_effect([])

    def test_slope_may_not_reuse_the_intercept_name(self) -> None:
        """A slope called ``(Intercept)`` would duplicate the intercept column."""
        labels = [0, 0, 1, 1]
        with self.assertRaisesRegex(ValueError, "column names must be unique"):
            random_effect(labels, slopes={"(Intercept)": [1.0, 2.0, 3.0, 4.0]})

    def test_term_length_must_match_observations(self) -> None:
        """A term built for 8 observations cannot be used with 20."""
        _, rows, response = _linear_data()
        short = random_effect([0, 0, 1, 1, 2, 2, 3, 3])
        with self.assertRaisesRegex(ValueError, "one level per observation"):
            fit_linear_mixed_model(rows, response, short)


class LinearFitGuardTest(unittest.TestCase):
    """Argument checks of ``fit_linear_mixed_model`` and its result."""

    def setUp(self) -> None:
        """Build one small data set and its term."""
        self.labels, self.rows, self.response = _linear_data()
        self.term = random_effect(self.labels)

    def _fit(self, **options):
        """Fit the shared data with the given options."""
        return fit_linear_mixed_model(
            self.rows, self.response, self.term, column_names=["a", "b"], **options
        )

    def test_option_names_are_checked(self) -> None:
        """Unknown denominator rules and optimizers are refused by name."""
        with self.assertRaisesRegex(ValueError, "denominator_df must be"):
            self._fit(denominator_df="kenward")
        with self.assertRaisesRegex(ValueError, "optimizer must be"):
            self._fit(optimizer="newton")

    def test_iteration_limit_and_tolerance_are_checked(self) -> None:
        """Wrong type, non-positive limit and out-of-range tolerance are refused."""
        with self.assertRaisesRegex(TypeError, "max_iterations must be an integer"):
            self._fit(max_iterations=10.0)
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            self._fit(max_iterations=0)
        for bad in (0.0, 1.0):
            with self.subTest(tolerance=bad):
                with self.assertRaisesRegex(ValueError, "tolerance must lie"):
                    self._fit(tolerance=bad)

    def test_as_many_fixed_effects_as_observations_is_refused(self) -> None:
        """Two rows and two fixed effects leave no residual degrees of freedom."""
        with self.assertRaisesRegex(ValueError, "more observations than fixed"):
            fit_linear_mixed_model(
                [(1.0, 0.0), (1.0, 1.0)], [1.0, 2.0], [], column_names=["a", "b"]
            )

    def test_stopping_at_the_iteration_limit_warns_and_flags(self) -> None:
        """One optimizer iteration cannot converge and must be reported."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = self._fit(max_iterations=1)
        self.assertFalse(fit.converged)
        self.assertIn("iteration limit", fit.message)
        self.assertTrue(
            any(issubclass(w.category, MixedModelConvergenceWarning) for w in caught)
        )

    def test_unknown_coefficient_name_is_a_key_error(self) -> None:
        """Looking up a name that is not a fixed-effect column raises KeyError."""
        fit = self._fit()
        self.assertEqual(fit.coefficient("b"), fit.coefficients[1])
        with self.assertRaisesRegex(KeyError, "unknown coefficient"):
            fit.coefficient("zz")

    def test_contrast_must_have_one_weight_per_coefficient_and_not_be_zero(
        self,
    ) -> None:
        """A contrast of the wrong length or with all weights zero is refused."""
        fit = self._fit()
        with self.assertRaisesRegex(ValueError, "one weight per coefficient"):
            fit.test_contrast([1.0])
        with self.assertRaisesRegex(ValueError, "must not be zero"):
            fit.test_contrast([0.0, 0.0])

    def test_asymptotic_contrast_has_infinite_df_and_normal_p_value(self) -> None:
        """Without Satterthwaite quantities the reference law is the normal.

        The two-sided normal p-value of a statistic ``t`` is
        ``erfc(|t| / sqrt(2))``; the estimate and the standard error are
        those of the second coefficient reported by the fit itself.
        """
        fit = self._fit(denominator_df="asymptotic")
        test = fit.test_contrast([0.0, 1.0])
        self.assertEqual(test.degrees_of_freedom, math.inf)
        self.assertEqual(test.estimate, fit.coefficients[1])
        self.assertAlmostEqual(
            test.statistic, fit.coefficients[1] / fit.standard_errors[1], places=10
        )
        expected = math.erfc(abs(test.statistic) / math.sqrt(2.0))
        self.assertAlmostEqual(test.p_value / expected, 1.0, delta=1e-9)


class LikelihoodRatioGuardTest(unittest.TestCase):
    """Argument checks of the mixed-model likelihood-ratio test."""

    def setUp(self) -> None:
        """Fit a reduced and a full ML model to one response."""
        labels, rows, response = _linear_data()
        self.rows = [(1.0,) for _ in response]
        self.response = response
        self.reduced = fit_linear_mixed_model(self.rows, response, [], method="ML")
        self.full = fit_linear_mixed_model(
            self.rows, response, random_effect(labels), method="ML"
        )

    def test_both_fits_must_use_the_same_response(self) -> None:
        """Models of different data have no common likelihood scale."""
        shifted = [value + 1.0 for value in self.response]
        other = fit_linear_mixed_model(self.rows, shifted, [], method="ML")
        with self.assertRaisesRegex(ValueError, "same response"):
            mixed_model_likelihood_ratio_test(other, self.full)

    def test_bootstrap_sample_count_is_checked(self) -> None:
        """The count must be a non-negative integer."""
        with self.assertRaisesRegex(TypeError, "bootstrap_samples must be an integer"):
            mixed_model_likelihood_ratio_test(
                self.reduced, self.full, bootstrap_samples=2.0
            )
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            mixed_model_likelihood_ratio_test(
                self.reduced, self.full, bootstrap_samples=-1
            )


class HelperGuardTest(unittest.TestCase):
    """The small numerical helpers behind the contrast tests."""

    def test_satterthwaite_df_hand_value(self) -> None:
        """``2 V^2 / (g' A g)`` is ``2 * 9 / 2 = 9`` for ``V = 3``, ``A = 2``."""
        self.assertEqual(mixed_models._satterthwaite(3.0, [1.0], ((2.0,),)), 9.0)

    def test_satterthwaite_is_nan_without_a_usable_covariance(self) -> None:
        """No covariance, or ``g' A g <= 0``, leaves the df undefined."""
        self.assertTrue(math.isnan(mixed_models._satterthwaite(3.0, [1.0], ())))
        self.assertTrue(math.isnan(mixed_models._satterthwaite(3.0, [1.0], ((0.0,),))))
        self.assertTrue(math.isnan(mixed_models._satterthwaite(3.0, [1.0], ((-1.0,),))))

    def test_infinite_statistic_has_zero_p_value(self) -> None:
        """An infinite statistic is beyond every finite quantile."""
        self.assertEqual(mixed_models._two_sided_p(math.inf, 5.0), 0.0)
        self.assertEqual(mixed_models._two_sided_p(-math.inf, math.inf), 0.0)


class GeneralizedFitGuardTest(unittest.TestCase):
    """Argument checks of the generalized mixed-model fit and deviance."""

    def setUp(self) -> None:
        """Build one small binary data set and its term."""
        self.labels, self.rows, self.response = _binary_data()
        self.term = random_effect(self.labels)

    def test_fit_option_checks(self) -> None:
        """Method, iteration limit and tolerance are validated before any work."""
        args = (self.rows, self.response, self.term)
        with self.assertRaisesRegex(ValueError, "method must be"):
            fit_generalized_linear_mixed_model(*args, method="pql")
        with self.assertRaisesRegex(TypeError, "max_iterations must be an integer"):
            fit_generalized_linear_mixed_model(*args, max_iterations=1.5)
        with self.assertRaisesRegex(ValueError, "max_iterations must be positive"):
            fit_generalized_linear_mixed_model(*args, max_iterations=0)
        with self.assertRaisesRegex(ValueError, "tolerance must lie"):
            fit_generalized_linear_mixed_model(*args, tolerance=1.0)

    def test_quadrature_order_must_be_an_integer(self) -> None:
        """A float or boolean node count is the wrong type."""
        with self.assertRaisesRegex(TypeError, "quadrature_points must be an integer"):
            glmm_deviance(
                self.rows,
                self.response,
                self.term,
                [1.0],
                [0.0, 0.0],
                quadrature_points=3.0,
            )

    def test_response_length_and_size_are_checked(self) -> None:
        """A short response and a design with as many columns as rows are refused."""
        with self.assertRaisesRegex(ValueError, "response length"):
            glmm_deviance(self.rows, self.response[:-1], self.term, [1.0], [0.0, 0.0])
        two = random_effect([0, 1])
        with self.assertRaisesRegex(ValueError, "more observations than fixed"):
            glmm_deviance([(1.0, 0.0), (1.0, 1.0)], [0.0, 1.0], two, [1.0], [0.0, 0.0])

    def test_offset_length_is_checked(self) -> None:
        """One offset per observation is required."""
        with self.assertRaisesRegex(ValueError, "offset must have one entry"):
            glmm_deviance(
                self.rows,
                self.response,
                self.term,
                [1.0],
                [0.0, 0.0],
                offset=[0.0, 0.0],
            )

    def test_at_least_one_random_effect_is_required(self) -> None:
        """A model without random effects is a plain GLM and is refused here."""
        with self.assertRaisesRegex(ValueError, "at least one random-effect term"):
            glmm_deviance(self.rows, self.response, [], [], [0.0, 0.0])

    def test_parameter_vectors_must_have_the_right_length(self) -> None:
        """One variance parameter and two fixed effects are expected."""
        with self.assertRaisesRegex(ValueError, "theta has the wrong length"):
            glmm_deviance(self.rows, self.response, self.term, [1.0, 1.0], [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "one value per design column"):
            glmm_deviance(self.rows, self.response, self.term, [1.0], [0.0])

    def test_quadrature_needs_a_single_scalar_random_effect(self) -> None:
        """A random slope has no scalar group integral, so several nodes fail."""
        slope = random_effect(self.labels, slopes={"x": [r[1] for r in self.rows]})
        with self.assertRaisesRegex(ValueError, "single scalar random effect"):
            glmm_deviance(
                self.rows,
                self.response,
                slope,
                [1.0, 0.0, 1.0],
                [0.0, 0.0],
                quadrature_points=5,
            )

    def test_zero_variance_laplace_deviance_is_the_bernoulli_deviance(self) -> None:
        """With every variance parameter zero the random slope term vanishes.

        The deviance is then ``-2 sum(y eta - log(1 + exp(eta)))`` at
        ``eta = b0 + b1 x``, a closed form that does not use the code under
        test; the tolerance of ``1e-9`` relative is the rounding of the
        exponentials and logarithms summed over 30 terms.
        """
        slope = random_effect(self.labels, slopes={"x": [r[1] for r in self.rows]})
        beta = (-0.4, 0.9)
        expected = 0.0
        for row, y in zip(self.rows, self.response, strict=True):
            eta = beta[0] + beta[1] * row[1]
            expected -= 2.0 * (y * eta - math.log1p(math.exp(eta)))
        value = glmm_deviance(
            self.rows, self.response, slope, [0.0, 0.0, 0.0], list(beta)
        )
        self.assertAlmostEqual(value / expected, 1.0, delta=1e-9)

    def test_stopping_at_the_iteration_limit_warns(self) -> None:
        """One optimizer iteration cannot converge and must be reported."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fit = fit_generalized_linear_mixed_model(
                self.rows, self.response, self.term, max_iterations=1
            )
        self.assertFalse(fit.converged)
        self.assertTrue(
            any(issubclass(w.category, MixedModelConvergenceWarning) for w in caught)
        )


class PoissonOverflowTest(unittest.TestCase):
    """A Poisson mean that overflows ``exp`` is refused, not returned as inf."""

    def test_linear_predictor_above_700_is_refused(self) -> None:
        """``exp(800)`` is not a binary64 number, so the deviance has no value."""
        labels = [0, 0, 0, 1, 1, 1, 2, 2, 2]
        rows = [(1.0,)] * 9
        counts = [1.0, 2.0, 0.0, 3.0, 1.0, 2.0, 0.0, 1.0, 1.0]
        for points in (1, 5):
            with self.subTest(quadrature_points=points):
                with self.assertRaisesRegex(ValueError, "linear predictor overflows"):
                    glmm_deviance(
                        rows,
                        counts,
                        random_effect(labels),
                        [1.0],
                        [800.0],
                        family="poisson",
                        quadrature_points=points,
                    )


if __name__ == "__main__":
    unittest.main()
