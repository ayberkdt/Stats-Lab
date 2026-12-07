"""Guard branches of the Bayesian and least-squares calibration routines.

The fixture is a straight line ``y = a + b x`` observed at ``x = 0, 1, 2, 3``.
Its unweighted least-squares fit has closed forms: for ``y = (1.0, 1.8, 2.2,
3.2)`` the slope is ``S_xy / S_xx = 3.5 / 5 = 0.7`` and the intercept
``2.05 - 0.7 * 1.5 = 1.0``; the residuals ``(0, 0.1, -0.2, 0.1)`` have sum of
squares ``0.06``, so the noise variance with ``n - d = 2`` degrees of freedom
is ``0.03``. A model is evaluated as ``a + b x``, which fixes every value that
``evaluate`` and ``predictions`` must return. Refusals are asserted by
exception type and a fragment of the message that names the reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.inverse import (
    CalibrationProblem,
    ErrorCorrelation,
    Experiment,
    NoiseModel,
    fisher_identifiability,
)
from uncertis.numerics import AutodiffUnsupportedError
from uncertis.stats.distributions import LogNormal, Normal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

_XS = (0.0, 1.0, 2.0, 3.0)
_YS = (1.0, 1.8, 2.2, 3.2)


def _line(parameters):
    """Return the straight-line response ``a + b x``."""
    return {"y": parameters["a"] + parameters["b"] * parameters["x"]}


def _two_outputs(parameters):
    """Return the line response and an unrelated second quantity."""
    return {"y": parameters["a"] + parameters["b"] * parameters["x"], "z": 0.0}


def _prior(a=None) -> JointInput:
    """Return the Gaussian prior ``a ~ N(0, 2)``, ``b ~ N(1, 1)``."""
    return JointInput.independent(
        RandomInput("a", Normal(0.0, 2.0) if a is None else a),
        RandomInput("b", Normal(1.0, 1.0)),
    )


def _model(function=_line, prior=None, extra: bool = False) -> ProbabilisticModel:
    """Return the line model with the quantity ``y`` (and ``z`` if ``extra``)."""
    quantities = (QuantityOfInterest("y", "line"),)
    if extra:
        quantities += (QuantityOfInterest("z", "other"),)
    return ProbabilisticModel(
        _prior() if prior is None else prior, function, quantities
    )


def _experiments(values=_YS) -> tuple[Experiment, ...]:
    """Return one experiment per abscissa."""
    return tuple(
        Experiment({"y": y}, {"x": x}) for x, y in zip(_XS, values, strict=True)
    )


def _problem(noise=None, **options) -> CalibrationProblem:
    """Return the line problem with known noise 0.3 unless ``noise`` is given."""
    noise = NoiseModel("y", standard_deviation=0.3) if noise is None else noise
    return CalibrationProblem(
        options.pop("model", _model()),
        options.pop("experiments", _experiments()),
        (noise,),
    )


class DeclarationGuardTests(unittest.TestCase):
    """NoiseModel and CalibrationProblem constructor guards."""

    def test_noise_model_values(self) -> None:
        """An empty quantity name and a negative discrepancy are refused."""
        with self.assertRaisesRegex(ValueError, "quantity must be a non-empty"):
            NoiseModel("", standard_deviation=1.0)
        with self.assertRaisesRegex(ValueError, "discrepancy_variance must be non-neg"):
            NoiseModel("y", standard_deviation=1.0, discrepancy_variance=-0.1)

    def test_problem_components(self) -> None:
        """Wrong component types and an empty experiment list are refused."""
        noise = (NoiseModel("y", standard_deviation=0.3),)
        with self.assertRaisesRegex(TypeError, "model must be a ProbabilisticModel"):
            CalibrationProblem("m", _experiments(), noise)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least one experiment"):
            CalibrationProblem(_model(), (), noise)
        with self.assertRaisesRegex(
            TypeError, r"experiments\[0\] must be an Experiment"
        ):
            CalibrationProblem(_model(), ("e",), noise)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, r"noise\[0\] must be a NoiseModel"):
            CalibrationProblem(_model(), _experiments(), ("n",))  # type: ignore[arg-type]

    def test_noise_for_an_undeclared_quantity(self) -> None:
        """A noise model must name a quantity of the model."""
        with self.assertRaisesRegex(ValueError, "is not a model quantity"):
            _problem(NoiseModel("w", standard_deviation=0.3))

    def test_noise_model_without_observations_is_ignored(self) -> None:
        """A correlated noise model of a quantity nobody observed adds no term.

        The model has a second quantity ``z`` with a noise model that carries
        an error correlation, but no experiment observes ``z``; the problem
        must have the four observations of ``y`` and no correlated group.
        """
        correlation = ErrorCorrelation(matrix=((1.0, 0.0), (0.0, 1.0)))
        problem = CalibrationProblem(
            _model(_two_outputs, extra=True),
            _experiments(),
            (
                NoiseModel("y", standard_deviation=0.3),
                NoiseModel("z", standard_deviation=0.3, correlation=correlation),
            ),
        )
        self.assertEqual(problem.observation_count, 4)
        self.assertFalse(problem.has_correlated_errors)


class IdentifiabilityGuardTests(unittest.TestCase):
    """Argument guards and the degenerate case of fisher_identifiability."""

    def test_jacobian_and_names_must_agree(self) -> None:
        """Rows must have one entry per name, and there must be rows."""
        with self.assertRaisesRegex(ValueError, "one column per parameter name"):
            fisher_identifiability([[1.0, 2.0]], ["a"])
        with self.assertRaisesRegex(ValueError, "one column per parameter name"):
            fisher_identifiability([], ["a"])

    def test_threshold_arguments(self) -> None:
        """``condition_warning > 1``, ``0 < rank_tolerance < 1``, scales positive."""
        rows = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "condition_warning must be greater"):
            fisher_identifiability(rows, ["a", "b"], condition_warning=1.0)
        with self.assertRaisesRegex(ValueError, "rank_tolerance must lie in"):
            fisher_identifiability(rows, ["a", "b"], rank_tolerance=1.0)
        with self.assertRaisesRegex(ValueError, "scales must be positive"):
            fisher_identifiability(rows, ["a", "b"], scales=[1.0])
        with self.assertRaisesRegex(ValueError, "scales must be positive"):
            fisher_identifiability(rows, ["a", "b"], scales=[1.0, 0.0])

    def test_zero_jacobian_has_rank_zero(self) -> None:
        """No parameter influences the data: rank 0, nothing identifiable."""
        result = fisher_identifiability([[0.0, 0.0]], ["a", "b"])
        self.assertEqual(result.rank, 0)
        self.assertFalse(result.identifiable)
        self.assertEqual(result.condition_number, math.inf)
        self.assertIsNotNone(result.warning)


class ModelEvaluationTests(unittest.TestCase):
    """Argument and output checks of the forward evaluation."""

    def test_vector_lengths(self) -> None:
        """``split``, ``correlation_lengths``, ``predictions`` check lengths."""
        problem = _problem()
        with self.assertRaisesRegex(ValueError, "parameters must have length 2"):
            problem.split([1.0])
        with self.assertRaisesRegex(ValueError, "parameters must have length 2"):
            problem.correlation_lengths([1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "theta length must equal"):
            problem.predictions([1.0])

    def test_evaluate_returns_the_model_output(self) -> None:
        """At ``a = 1, b = 0.5`` and ``x = 2`` the line is ``1 + 0.5 * 2 = 2``."""
        outputs = _problem().evaluate([1.0, 0.5], {"x": 2.0})
        self.assertEqual(outputs["y"], 2.0)

    def test_model_output_must_be_a_mapping(self) -> None:
        """A model returning a list is refused."""
        problem = _problem(model=_model(lambda parameters: [1.0]))
        with self.assertRaisesRegex(TypeError, "model output must be a mapping"):
            problem.predictions([1.0, 0.5])

    def test_missing_quantity_is_refused(self) -> None:
        """A model output without the observed quantity is a ValueError."""
        problem = _problem(model=_model(lambda parameters: {"other": 1.0}))
        with self.assertRaisesRegex(ValueError, "missing QoI 'y'"):
            problem.predictions([1.0, 0.5])


class PriorAndLikelihoodBoundaryTests(unittest.TestCase):
    """Out-of-range noise scales and parameters give zero density."""

    def setUp(self) -> None:
        """Build the unknown-noise and the bounded-prior problems."""
        self.unknown = _problem(
            NoiseModel("y", standard_deviation_prior=LogNormal(0.0, 1.0))
        )
        self.bounded = _problem(
            NoiseModel("y", standard_deviation_prior=Uniform(0.1, 0.5))
        )

    def test_vector_length_is_checked(self) -> None:
        """The posterior and its gradients refuse a vector of the wrong length."""
        problem = _problem()
        for method in (
            problem.log_posterior_and_gradient,
            problem.standard_log_posterior_and_gradient,
            problem.standard_log_posterior,
        ):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "must have length 2"):
                    method([0.0])

    def test_log_prior_of_an_underflowing_scale(self) -> None:
        """``log sigma = -800`` underflows ``exp`` to 0: prior density zero."""
        self.assertEqual(self.unknown.log_prior([0.0, 1.0, -800.0]), -math.inf)

    def test_gradient_of_the_posterior_at_impossible_noise(self) -> None:
        """A noise scale that overflows or underflows has posterior density zero.

        ``log sigma = 710`` overflows ``exp`` and ``-800`` underflows it; the
        value is ``-inf`` in the physical and the standardized coordinates.
        """
        for eta in (710.0, -800.0):
            with self.subTest(eta=eta):
                value, _ = self.unknown.log_posterior_and_gradient([0.0, 1.0, eta])
                self.assertEqual(value, -math.inf)
                value, _ = self.unknown.standard_log_posterior_and_gradient(
                    [0.0, 0.0, eta]
                )
                self.assertEqual(value, -math.inf)

    def test_gradient_with_noise_outside_the_prior_support(self) -> None:
        """A scale of 2 is outside ``Uniform(0.1, 0.5)``: density zero.

        At ``sigma = 0.3`` inside the support the value is finite.
        """
        inside, _ = self.bounded.log_posterior_and_gradient([0.0, 1.0, math.log(0.3)])
        outside, _ = self.bounded.log_posterior_and_gradient([0.0, 1.0, math.log(2.0)])
        self.assertTrue(math.isfinite(inside))
        self.assertEqual(outside, -math.inf)

    def test_gradient_with_parameter_outside_the_prior_support(self) -> None:
        """``a = 5`` is outside ``Uniform(0, 2)``: density zero."""
        problem = _problem(model=_model(prior=_prior(Uniform(0.0, 2.0))))
        value, _ = problem.log_posterior_and_gradient([5.0, 1.0])
        self.assertEqual(value, -math.inf)

    def test_standardized_likelihood_is_finite_for_ordinary_noise(self) -> None:
        """A standardized noise coordinate of 40 still maps to a finite scale."""
        self.assertTrue(
            math.isfinite(self.unknown.standard_log_likelihood([0.0, 0.0, 40.0]))
        )


class CorrelatedErrorBoundaryTests(unittest.TestCase):
    """Kernel-correlated errors with an impossible scale or length."""

    def setUp(self) -> None:
        """Build problems with an unknown scale and with an unknown length."""
        kernel = ErrorCorrelation(condition="x", length=0.6)
        self.unknown_scale = _problem(
            NoiseModel(
                "y", standard_deviation_prior=LogNormal(0.0, 1.0), correlation=kernel
            )
        )
        self.unknown_length = _problem(
            NoiseModel(
                "y",
                standard_deviation=0.3,
                correlation=ErrorCorrelation(
                    condition="x", length_prior=LogNormal(0.0, 1.0)
                ),
            )
        )

    def test_overflowing_scale_has_zero_likelihood(self) -> None:
        """``log sigma = 710`` gives an infinite scale; both densities vanish."""
        point = [0.0, 1.0, 710.0]
        self.assertEqual(self.unknown_scale.log_likelihood(point), -math.inf)
        value, _ = self.unknown_scale.log_posterior_and_gradient(point)
        self.assertEqual(value, -math.inf)

    def test_impossible_length_has_zero_likelihood(self) -> None:
        """A length of ``exp(710)`` or ``exp(-800)`` is not a usable length."""
        for eta in (710.0, -800.0):
            with self.subTest(eta=eta):
                point = [0.0, 1.0, eta]
                self.assertEqual(self.unknown_length.log_likelihood(point), -math.inf)
                value, _ = self.unknown_length.log_posterior_and_gradient(point)
                self.assertEqual(value, -math.inf)

    def test_singular_covariance_has_zero_likelihood(self) -> None:
        """A length of ``exp(40)`` makes the kernel matrix numerically singular.

        All entries of the exponential kernel round to 1, so the Cholesky
        factorization fails; the likelihood is ``-inf`` in the physical and the
        reverse-mode evaluations, and finite for a moderate length.
        """
        singular = [0.0, 1.0, 40.0]
        self.assertEqual(self.unknown_length.log_likelihood(singular), -math.inf)
        value, _ = self.unknown_length.log_posterior_and_gradient(singular)
        self.assertEqual(value, -math.inf)
        self.assertTrue(
            math.isfinite(self.unknown_length.log_likelihood([0.0, 1.0, -40.0]))
        )


class DeclaredCorrelationGradientTests(unittest.TestCase):
    """Reverse-mode gradient with a declared correlation matrix."""

    def test_gradient_agrees_with_central_differences(self) -> None:
        """The traced value equals the plain value; the gradient matches differences.

        The matrix is the AR(1) correlation ``0.5^|i-j|``. Both evaluations run
        the same Cholesky arithmetic, so the values agree to rounding (1e-12);
        a central difference with step 1e-6 has truncation error of order
        ``h^2 f'''`` and rounding error of order ``eps f / h``, both far below
        the 1e-5 used. The matrix is checked with and without an added
        discrepancy variance, which takes a different route in the code.
        """
        matrix = tuple(tuple(0.5 ** abs(i - j) for j in range(4)) for i in range(4))
        for discrepancy in (0.0, 0.01):
            with self.subTest(discrepancy_variance=discrepancy):
                problem = _problem(
                    NoiseModel(
                        "y",
                        standard_deviation=0.3,
                        discrepancy_variance=discrepancy,
                        correlation=ErrorCorrelation(matrix=matrix),
                    )
                )
                point = [0.2, 0.9]
                value, gradient = problem.log_posterior_and_gradient(point)
                self.assertAlmostEqual(value, problem.log_posterior(point), delta=1e-12)
                step = 1e-6
                for k in range(2):
                    up = list(point)
                    down = list(point)
                    up[k] += step
                    down[k] -= step
                    difference = (
                        problem.log_posterior(up) - problem.log_posterior(down)
                    ) / (2.0 * step)
                    self.assertAlmostEqual(gradient[k], difference, delta=1e-5)


class ReverseModeModelOutputTests(unittest.TestCase):
    """Model outputs the reverse-mode evaluation cannot use."""

    def test_non_mapping_output_is_reported_as_untraceable(self) -> None:
        """A list output cannot be traced; the error names reverse mode."""
        problem = _problem(model=_model(lambda parameters: [1.0]))
        with self.assertRaisesRegex(AutodiffUnsupportedError, "cannot trace"):
            problem.log_posterior_and_gradient([0.0, 1.0])

    def test_missing_quantity_in_the_traced_output(self) -> None:
        """A model output without the observed quantity is a ValueError."""
        problem = _problem(model=_model(lambda parameters: {"other": parameters["a"]}))
        with self.assertRaisesRegex(ValueError, "missing QoI 'y'"):
            problem.log_posterior_and_gradient([0.0, 1.0])


class LeastSquaresGuardTests(unittest.TestCase):
    """Guards and closed-form result of fit_least_squares."""

    def test_initial_length(self) -> None:
        """The starting point needs one entry per parameter."""
        with self.assertRaisesRegex(ValueError, "initial must match"):
            _problem().fit_least_squares([1.0])

    def test_noise_estimation_needs_more_data_than_parameters(self) -> None:
        """Two observations cannot give both two parameters and a noise scale."""
        problem = CalibrationProblem(
            _model(),
            _experiments()[:2],
            (NoiseModel("y", standard_deviation_prior=LogNormal(0.0, 1.0)),),
        )
        with self.assertRaisesRegex(ValueError, "more observations than parameters"):
            problem.fit_least_squares()

    def test_unconverged_reweighting_still_reports_the_closed_form(self) -> None:
        """With no reweighting pass left the estimate is the unweighted fit.

        Data ``(1.0, 1.8, 2.2, 3.2)`` give intercept 1.0, slope 0.7 and the
        noise variance ``0.06 / (4 - 2) = 0.03``.
        """
        problem = _problem(
            NoiseModel("y", standard_deviation_prior=LogNormal(0.0, 1.0))
        )
        result = problem.fit_least_squares(max_reweights=0)
        self.assertAlmostEqual(result.estimate[0], 1.0, delta=1e-8)
        self.assertAlmostEqual(result.estimate[1], 0.7, delta=1e-8)
        self.assertAlmostEqual(
            result.noise_standard_deviations["y"], math.sqrt(0.03), delta=1e-8
        )


class SamplingGuardTests(unittest.TestCase):
    """Argument guards of sample_posterior."""

    def test_dispersion_must_be_positive(self) -> None:
        """A non-positive start dispersion is refused before any sampling."""
        with self.assertRaisesRegex(ValueError, "dispersion must be positive"):
            _problem().sample_posterior(dispersion=0.0, draws=10, warmup=10, chains=2)


if __name__ == "__main__":
    unittest.main()
