"""Guard branches of the Kennedy-O'Hagan discrepancy calibration.

Expected values are closed forms. The fixture is the line ``y = c_0 + c_1 x`` at
``x = 0, 1, 2, 3`` with known noise and independent Gaussian priors
``c_0 ~ N(0, 2^2)`` and ``c_1 ~ N(1, 1)``; without a discrepancy the posterior
is Gaussian with precision ``diag(1/4, 1) + X'X / s^2`` and mean
``P^-1 (diag(1/4, 1) mu + X'y / s^2)``, solved here by hand for a two-by-two
system. Prediction intervals are checked on mixtures whose quantiles are known:
one Gaussian (the normal quantile from ``statistics.NormalDist``), point
masses (type-7 sample quantile) and an equal mixture of a point mass at 0 and
``N(10, 1)``. Refusals are asserted by exception type and a fragment of the
message that names the reason.
"""

from __future__ import annotations

import math
import statistics
import unittest
import warnings

from uncertis.inverse import (
    DiscrepancyCalibration,
    DiscrepancyProcess,
    Experiment,
    KnownNoise,
    LogLinearNoise,
    discrepancy_kernel,
)
from uncertis.inverse.nonlinear.discrepancy import (
    DiscrepancyFit,
    DiscrepancyPrediction,
)
from uncertis.stats.distributions import LogNormal, Normal, Uniform
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput

_XS = (0.0, 1.0, 2.0, 3.0)
_YS = (1.0, 1.8, 2.2, 3.2)
_SIGMA = 0.3


def _line(parameters):
    """Return ``c0 + c1 x``."""
    return {"y": parameters["c0"] + parameters["c1"] * parameters["x"]}


def _model(function=_line) -> ProbabilisticModel:
    """Return the line simulator with Gaussian priors on both coefficients."""
    prior = JointInput.independent(
        RandomInput("c0", Normal(0.0, 2.0)), RandomInput("c1", Normal(1.0, 1.0))
    )
    return ProbabilisticModel(prior, function, (QuantityOfInterest("y", "line"),))


def _experiments() -> tuple[Experiment, ...]:
    """Return one experiment per abscissa."""
    return tuple(Experiment({"y": y}, {"x": x}) for x, y in zip(_XS, _YS, strict=True))


def _fixed_process() -> DiscrepancyProcess:
    """Return a discrepancy with fixed ``sigma_delta = 0.2`` and length 1."""
    return DiscrepancyProcess(("x",), standard_deviation=0.2, length_scales=(1.0,))


def _free_process() -> DiscrepancyProcess:
    """Return a discrepancy with log-normal priors on ``sigma_delta`` and length."""
    return DiscrepancyProcess(
        ("x",),
        standard_deviation_prior=LogNormal(math.log(0.2), 0.5),
        length_scale_priors=(LogNormal(0.0, 0.5),),
    )


def _plain() -> DiscrepancyCalibration:
    """Return the problem without a discrepancy."""
    return DiscrepancyCalibration(
        _model(), _experiments(), "y", KnownNoise(_SIGMA), None
    )


def _linear_posterior_mean() -> tuple[float, float]:
    """Return the exact posterior mean of ``(c0, c1)`` of the plain problem."""
    weight = 1.0 / (_SIGMA * _SIGMA)
    sxx = [[sum(weight * x**i * x**j for x in _XS) for j in range(2)] for i in range(2)]
    sxy = [
        sum(weight * x**i * y for x, y in zip(_XS, _YS, strict=True)) for i in range(2)
    ]
    precision = [[sxx[0][0] + 0.25, sxx[0][1]], [sxx[1][0], sxx[1][1] + 1.0]]
    rhs = [sxy[0] + 0.0 / 4.0, sxy[1] + 1.0]
    det = precision[0][0] * precision[1][1] - precision[0][1] * precision[1][0]
    return (
        (precision[1][1] * rhs[0] - precision[0][1] * rhs[1]) / det,
        (precision[0][0] * rhs[1] - precision[1][0] * rhs[0]) / det,
    )


class KernelAndDeclarationTests(unittest.TestCase):
    """discrepancy_kernel arguments and the declaration dataclasses."""

    def test_unknown_kernel(self) -> None:
        """Only the two listed kernels exist."""
        with self.assertRaisesRegex(ValueError, "kernel must be one of"):
            discrepancy_kernel("rbf", (0.0,), (1.0,), (1.0,), 1.0)

    def test_inputs_and_length_scales_must_agree(self) -> None:
        """A length-scale vector of the wrong length is refused."""
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            discrepancy_kernel(
                "squared_exponential", (0.0, 0.0), (1.0, 1.0), (1.0,), 1.0
            )

    def test_process_length_scale_declaration(self) -> None:
        """Give fixed length scales or priors, one per input, never both."""
        with self.assertRaisesRegex(ValueError, "exactly one of length_scales"):
            DiscrepancyProcess(("x",), standard_deviation=0.1)
        with self.assertRaisesRegex(ValueError, "one law per input"):
            DiscrepancyProcess(
                ("x",),
                standard_deviation=0.1,
                length_scale_priors=(LogNormal(0.0, 1.0), LogNormal(0.0, 1.0)),
            )

    def test_default_covariate_names(self) -> None:
        """Without names the covariates are called ``g1, g2, ...``."""
        noise = LogLinearNoise(
            lambda c: (c["x"], c["x"]),
            Normal(0.0, 1.0),
            (Normal(0.0, 1.0), Normal(0.0, 1.0)),
        )
        self.assertEqual(noise.covariate_names, ("g1", "g2"))

    def test_covariates_must_return_one_value_per_slope(self) -> None:
        """A covariate map with the wrong number of values is refused."""
        noise = LogLinearNoise(
            lambda c: (1.0, 2.0), Normal(0.0, 1.0), (Normal(0.0, 1.0),)
        )
        with self.assertRaisesRegex(ValueError, "covariates must return 1 values"):
            noise.evaluate({"x": 0.0})


class ProblemDeclarationTests(unittest.TestCase):
    """DiscrepancyCalibration constructor and evaluation guards."""

    def test_component_types(self) -> None:
        """Model, noise and discrepancy must have their declared types."""
        with self.assertRaisesRegex(TypeError, "model must be a ProbabilisticModel"):
            DiscrepancyCalibration("m", _experiments(), "y", KnownNoise(_SIGMA))  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "noise must be KnownNoise"):
            DiscrepancyCalibration(_model(), _experiments(), "y", 0.3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "discrepancy must be a Discrepancy"):
            DiscrepancyCalibration(
                _model(),
                _experiments(),
                "y",
                KnownNoise(_SIGMA),
                "gp",  # type: ignore[arg-type]
            )

    def test_experiment_guards(self) -> None:
        """Empty, mistyped and non-observing experiments are refused."""
        noise = KnownNoise(_SIGMA)
        with self.assertRaisesRegex(ValueError, "at least one experiment"):
            DiscrepancyCalibration(_model(), (), "y", noise)
        with self.assertRaisesRegex(
            TypeError, r"experiments\[0\] must be an Experiment"
        ):
            DiscrepancyCalibration(_model(), ("e",), "y", noise)  # type: ignore[arg-type]
        silent = (Experiment({"z": 1.0}, {"x": 0.0}),)
        with self.assertRaisesRegex(ValueError, "experiment 0 does not observe"):
            DiscrepancyCalibration(_model(), silent, "y", noise)

    def test_discrepancy_input_must_not_be_a_parameter(self) -> None:
        """A discrepancy over a calibration parameter is refused."""
        process = DiscrepancyProcess(
            ("c0",), standard_deviation=0.2, length_scales=(1.0,)
        )
        with self.assertRaisesRegex(ValueError, "discrepancy inputs name parameters"):
            DiscrepancyCalibration(
                _model(), _experiments(), "y", KnownNoise(_SIGMA), process
            )

    def test_simulator_output_checks(self) -> None:
        """A non-mapping output and a missing quantity are refused."""
        listing = DiscrepancyCalibration(
            _model(lambda p: [1.0]), _experiments(), "y", KnownNoise(_SIGMA)
        )
        with self.assertRaisesRegex(TypeError, "model output must be a mapping"):
            listing.predictions([0.0, 1.0])
        missing = DiscrepancyCalibration(
            _model(lambda p: {"w": 1.0}), _experiments(), "y", KnownNoise(_SIGMA)
        )
        with self.assertRaisesRegex(ValueError, "missing QoI 'y'"):
            missing.predictions([0.0, 1.0])

    def test_vector_lengths(self) -> None:
        """Parameter vectors of the wrong length are refused."""
        problem = _plain()
        with self.assertRaisesRegex(ValueError, "theta length must equal"):
            problem.predictions([0.0])
        for method in (
            problem.log_posterior,
            problem.standard_log_posterior,
        ):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(ValueError, "must have length 2"):
                    method([0.0])

    def test_covariance_needs_a_discrepancy(self) -> None:
        """Without a process there is no discrepancy covariance, only noise.

        The marginal covariance of the plain problem is the diagonal noise
        ``0.3^2``.
        """
        problem = _plain()
        with self.assertRaisesRegex(ValueError, "no discrepancy process"):
            problem.discrepancy_covariance(0.2, (1.0,))
        marginal = problem.marginal_covariance([0.0, 1.0])
        for i, row in enumerate(marginal):
            for j, value in enumerate(row):
                expected = _SIGMA**2 if i == j else 0.0
                self.assertAlmostEqual(value, expected, delta=1e-15)


class ImpossibleHyperparameterTests(unittest.TestCase):
    """Hyperparameters outside their support give zero density."""

    def test_overflowing_and_underflowing_scales(self) -> None:
        """``log sigma_delta = 710`` overflows; ``-800`` underflows ``exp``.

        Both have prior density zero and likelihood zero, in physical and
        standardized coordinates.
        """
        problem = DiscrepancyCalibration(
            _model(), _experiments(), "y", KnownNoise(_SIGMA), _free_process()
        )
        for eta in (710.0, -800.0):
            with self.subTest(eta=eta):
                point = [0.0, 1.0, eta, 0.0]
                self.assertEqual(problem.log_prior(point), -math.inf)
                self.assertEqual(problem.log_posterior(point), -math.inf)
                self.assertEqual(
                    problem.standard_log_posterior([0.0, 0.0, eta, 0.0]), -math.inf
                )
        self.assertEqual(problem.log_likelihood([0.0, 1.0, 710.0, 0.0]), -math.inf)

    def test_prior_support_of_hyperparameters_and_noise_coefficients(self) -> None:
        """A hyperparameter or noise coefficient outside its support has density 0."""
        bounded = DiscrepancyProcess(
            ("x",),
            standard_deviation_prior=Uniform(0.1, 0.5),
            length_scale_priors=(LogNormal(0.0, 0.5),),
        )
        problem = DiscrepancyCalibration(
            _model(), _experiments(), "y", KnownNoise(_SIGMA), bounded
        )
        self.assertEqual(problem.log_prior([0.0, 1.0, math.log(2.0), 0.0]), -math.inf)
        noise = LogLinearNoise(lambda c: (), Uniform(-2.0, 0.0))
        hetero = DiscrepancyCalibration(_model(), _experiments(), "y", noise)
        self.assertEqual(hetero.log_prior([0.0, 1.0, 1.0]), -math.inf)
        self.assertTrue(math.isfinite(hetero.log_prior([0.0, 1.0, -1.0])))

    def test_noise_scale_that_overflows_gives_zero_likelihood(self) -> None:
        """``a = 800`` makes ``exp(a)`` infinite: the likelihood is zero."""
        noise = LogLinearNoise(lambda c: (), Normal(0.0, 1.0))
        problem = DiscrepancyCalibration(_model(), _experiments(), "y", noise)
        self.assertEqual(problem.log_likelihood([0.0, 1.0, 800.0]), -math.inf)


class FitTests(unittest.TestCase):
    """fit with restarts, and the covariance accessors of DiscrepancyFit."""

    def test_restarts_reach_the_conjugate_posterior_mean(self) -> None:
        """With known noise and no discrepancy the MAP is the Gaussian mean.

        Restarts are drawn from the prior; the posterior is strictly concave,
        so every start leads to the same maximizer and the best one equals the
        closed-form mean up to the optimizer tolerance (1e-5).
        """
        fit = _plain().fit(restarts=2, seed=3)
        mean = _linear_posterior_mean()
        self.assertAlmostEqual(fit.estimate[0], mean[0], delta=1e-5)
        self.assertAlmostEqual(fit.estimate[1], mean[1], delta=1e-5)

    def test_fit_argument_guards(self) -> None:
        """Unknown objectives and bad starts are refused."""
        problem = _plain()
        with self.assertRaisesRegex(ValueError, "objective must be"):
            problem.fit(objective="map")
        with self.assertRaisesRegex(ValueError, "initial must have length 2"):
            problem.fit(initial=[0.0])

    def test_fit_without_a_covariance(self) -> None:
        """Standard errors and correlations are refused without a Hessian."""
        fit = DiscrepancyFit(("a",), (1.0,), None, 0.0, "posterior", True, 1, None)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "Hessian was not positive definite"):
            fit.standard_errors  # noqa: B018
        with self.assertRaisesRegex(ValueError, "Hessian was not positive definite"):
            fit.correlation()

    def test_correlation_of_a_known_covariance(self) -> None:
        """The correlation of ``[[4, 1.2], [1.2, 9]]`` has off-diagonal 1.2 / 6."""
        fit = DiscrepancyFit(
            ("a", "b"),
            (0.0, 0.0),
            ((4.0, 1.2), (1.2, 9.0)),
            0.0,
            "posterior",
            True,
            1,
            None,  # type: ignore[arg-type]
        )
        correlation = fit.correlation()
        self.assertAlmostEqual(correlation[0][1], 0.2, delta=1e-12)
        self.assertAlmostEqual(correlation[0][0], 1.0, delta=1e-12)

    def test_start_with_an_overflowing_objective_is_refused(self) -> None:
        """A start so far out that the Gaussian prior overflows is refused."""
        with self.assertRaisesRegex(ValueError, "non-finite objective"):
            _plain().fit(initial=[1e200, 0.0])


class SamplingAndPredictionGuardTests(unittest.TestCase):
    """Argument guards of sample_posterior, predict and identifiability."""

    def setUp(self) -> None:
        """Build the plain problem and its fit."""
        self.problem = _plain()
        self.fit = self.problem.fit()

    def test_sampling_arguments(self) -> None:
        """Unknown method, non-positive dispersion and zero chains are refused."""
        with self.assertRaisesRegex(ValueError, "method must be"):
            self.problem.sample_posterior(method="gibbs")
        with self.assertRaisesRegex(ValueError, "dispersion must be positive"):
            self.problem.sample_posterior(dispersion=-1.0)
        with self.assertRaisesRegex(ValueError, "chains must be positive"):
            self.problem.sample_posterior(chains=0)

    def test_predict_arguments(self) -> None:
        """Empty draws, zero ``max_draws`` and bad known-noise vectors are refused."""
        new = [{"x": 1.5}]
        with self.assertRaisesRegex(ValueError, "at least one parameter draw"):
            self.problem.predict([], new)
        with self.assertRaisesRegex(ValueError, "max_draws must be positive"):
            self.problem.predict(self.fit, new, max_draws=0)
        with self.assertRaisesRegex(ValueError, "one per condition"):
            self.problem.predict(
                self.fit, new, observation_standard_deviations=[0.3, 0.3]
            )
        with self.assertRaisesRegex(ValueError, "one per condition"):
            self.problem.predict(self.fit, new, observation_standard_deviations=[0.0])

    def test_predict_with_every_draw_kept(self) -> None:
        """``max_draws=None`` keeps the single draw of a fit."""
        predictions = self.problem.predict(self.fit, [{"x": 1.5}], max_draws=None)
        self.assertEqual(len(predictions), 1)

    def test_hamiltonian_sampling_returns_the_sampler_result(self) -> None:
        """The ``hmc`` method keeps the Hamiltonian diagnostics."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            posterior = self.problem.sample_posterior(
                draws=10, warmup=10, chains=2, method="hmc", seed=1
            )
        self.assertIsNotNone(posterior.sampler)
        self.assertEqual(posterior.vector.names, self.problem.vector_names)

    def test_identifiability_arguments(self) -> None:
        """Thresholds are validated, and a fit needs a covariance."""
        with self.assertRaisesRegex(ValueError, "correlation_warning must lie in"):
            self.problem.identifiability(self.fit, correlation_warning=1.0)
        with self.assertRaisesRegex(ValueError, "ratio_warning must lie in"):
            self.problem.identifiability(self.fit, ratio_warning=0.0)
        bare = DiscrepancyFit(
            self.fit.names,
            self.fit.estimate,
            None,
            0.0,
            "posterior",
            True,
            1,
            None,  # type: ignore[arg-type]
        )
        with self.assertRaisesRegex(ValueError, "fit has no covariance"):
            self.problem.identifiability(bare)

    def test_identifiability_reports_correlation_of_theta_and_discrepancy(self) -> None:
        """A strongly correlated fit covariance triggers the warning text.

        The covariance below has correlation 0.9 between ``c1`` and
        ``log sigma_delta``, above the default 0.5, so the largest absolute
        correlation is 0.9 and the warning mentions the confounding.
        """
        problem = DiscrepancyCalibration(
            _model(), _experiments(), "y", KnownNoise(_SIGMA), _free_process()
        )
        size = problem.dimension
        sigma_index = problem.vector_names.index("log_sigma_delta")
        edited = [[1.0 if i == j else 0.0 for j in range(size)] for i in range(size)]
        edited[1][sigma_index] = edited[sigma_index][1] = 0.9
        fit = DiscrepancyFit(
            problem.vector_names,
            (0.0,) * size,
            tuple(tuple(row) for row in edited),
            0.0,
            "posterior",
            True,
            1,
            None,  # type: ignore[arg-type]
        )
        report = problem.identifiability(fit)
        self.assertAlmostEqual(report.max_abs_cross_correlation, 0.9, delta=1e-12)
        self.assertIsNotNone(report.warning)
        self.assertIn("correlated a posteriori", report.warning or "")


class PredictionIntervalTests(unittest.TestCase):
    """Predictive intervals of hand-built mixtures."""

    @staticmethod
    def _prediction(means, variances) -> DiscrepancyPrediction:
        """Return a prediction with zero simulator part and the given moments."""
        return DiscrepancyPrediction(
            {"x": 0.0}, (0.0,) * len(means), tuple(means), tuple(variances), None
        )

    def test_probability_must_lie_in_the_open_unit_interval(self) -> None:
        """Probabilities of 0 and 1 have no finite central interval."""
        prediction = self._prediction((0.0,), (1.0,))
        for bad in (0.0, 1.0, -0.5):
            with self.subTest(probability=bad):
                with self.assertRaisesRegex(
                    ValueError, "strictly between zero and one"
                ):
                    prediction.interval(bad)

    def test_single_gaussian_matches_the_normal_quantile(self) -> None:
        """One draw ``N(2, 4)`` has the 95 % interval ``2 -+ 1.959964 * 2``.

        The bisection stops at ``1e-12`` relative to the scale, so 1e-9 is
        generous.
        """
        interval = self._prediction((2.0,), (4.0,)).interval(0.95)
        z = statistics.NormalDist().inv_cdf(0.975)
        self.assertAlmostEqual(interval[0], 2.0 - 2.0 * z, delta=1e-9)
        self.assertAlmostEqual(interval[1], 2.0 + 2.0 * z, delta=1e-9)

    def test_point_masses_use_the_sample_quantile(self) -> None:
        """Without variance the mixture is the sample ``(1, 2, 3, 4)``.

        The type-7 quantiles at 0.25 and 0.75 are ``1 + 0.75 = 1.75`` and
        ``1 + 2.25 = 3.25``.
        """
        interval = self._prediction((1.0, 2.0, 3.0, 4.0), (0.0,) * 4).interval(0.5)
        self.assertAlmostEqual(interval[0], 1.75, delta=1e-12)
        self.assertAlmostEqual(interval[1], 3.25, delta=1e-12)

    def test_point_mass_mixed_with_a_gaussian(self) -> None:
        """Half a point mass at 0 and half ``N(10, 1)``.

        The mixture cdf is ``0.5 [x >= 0] + 0.5 Phi(x - 10)``: the quantile at
        0.25 sits at the jump (0) and the one at 0.75 solves ``Phi(x - 10) =
        1/2``, that is 10.
        """
        interval = self._prediction((0.0, 10.0), (0.0, 1.0)).interval(0.5)
        self.assertAlmostEqual(interval[0], 0.0, delta=1e-9)
        self.assertAlmostEqual(interval[1], 10.0, delta=1e-9)


if __name__ == "__main__":
    unittest.main()
