"""A Gaussian-process fit must not depend on a positive scale of the outputs.

The training data are ``s (sin 3x + x / 2)`` at eight points of ``[0, 1]``. The
fit standardizes the outputs, so for every finite ``s`` from ``1e-300`` to
``1e300`` the predictive mean and standard deviation must be ``s`` times those
of the ``s = 1`` fit, and the log marginal likelihood in original units must
differ from the ``s = 1`` value by the Jacobian of the scale, ``-n log s``.
A scale that is a power of two changes no bit of the standardized data, so the
agreement there is exact; for a decimal scale the standardized targets differ
in the last bit, which moves the optimizer's hyperparameters by a relative
amount well below ``1e-6``, so those are compared at ``1e-6``.

Inputs are covered by a refusal, not an equivariance: the search box
``|log length scale| <= 25`` is a stated limit of the fit, so an input spread
outside ``[2 exp(-25), 2 exp(25)]`` must be refused before any optimization,
with a message that names the spread.

References:
    [REF-RASMUSSEN-WILLIAMS-2006, Chapters 2 and 5].

"""

from __future__ import annotations

import math
import unittest
from unittest import mock

from uncertis.core import RandomStream
from uncertis.stats.distributions import Normal
from uncertis.uq import QuantityOfInterest
from uncertis.uq.modeling import JointInput, ProbabilisticModel, RandomInput
from uncertis.uq.surrogates import gaussian_process
from uncertis.uq.surrogates.gaussian_process import (
    GaussianProcessRegression,
    GaussianProcessRegularization,
    fit_gaussian_process,
    fit_gaussian_process_to_model,
)

XS = [(i / 7.0,) for i in range(8)]
BASE_VALUES = [math.sin(3.0 * x[0]) + 0.5 * x[0] for x in XS]
PROBE = (0.4,)
DECIMAL_SCALES = (1e-300, 1e-150, 1e150, 1e155, 1e160, 1e300)
BINARY_EXPONENTS = (-990, -500, 500, 990)


def fit(
    scale: float, x_scale: float = 1.0, **options: object
) -> GaussianProcessRegression:
    """Fit the sine data multiplied by ``scale`` on inputs multiplied by ``x_scale``."""
    points = [(x_scale * x[0],) for x in XS]
    values = [scale * v for v in BASE_VALUES]
    return fit_gaussian_process(points, values, seed=3, **options)  # type: ignore[arg-type]


class OutputScaleEquivariance(unittest.TestCase):
    """The fit and its predictions scale with the outputs."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the unit-scale reference once."""
        cls.base = fit(1.0)
        cls.base_mean = cls.base.predict(PROBE)
        cls.base_sd = cls.base.predict_with_standard_deviation(PROBE)[1]

    def test_decimal_scales_predict_equivariantly(self) -> None:
        """Mean and standard deviation divided by ``s`` equal the unit fit."""
        for scale in DECIMAL_SCALES:
            with self.subTest(scale=scale):
                model = fit(scale)
                mean, sd = model.predict_with_standard_deviation(PROBE)
                self.assertAlmostEqual(mean / scale / self.base_mean, 1.0, delta=1e-6)
                self.assertAlmostEqual(sd / scale / self.base_sd, 1.0, delta=1e-5)
                self.assertAlmostEqual(
                    model.predict(PROBE) / scale / self.base_mean, 1.0, delta=1e-6
                )

    def test_power_of_two_scales_are_exact(self) -> None:
        """A power-of-two scale multiplies mean and deviation exactly."""
        for exponent in BINARY_EXPONENTS:
            with self.subTest(exponent=exponent):
                model = fit(math.ldexp(1.0, exponent))
                mean, sd = model.predict_with_standard_deviation(PROBE)
                self.assertEqual(mean, math.ldexp(self.base_mean, exponent))
                self.assertEqual(sd, math.ldexp(self.base_sd, exponent))

    def test_variance_follows_where_representable(self) -> None:
        """The variance is ``s^2`` times the unit variance up to ``s = 1e150``."""
        base_variance = self.base.predict_with_variance(PROBE)[1]
        for scale in (1e-150, 1e-100, 1e100, 1e150):
            with self.subTest(scale=scale):
                variance = fit(scale).predict_with_variance(PROBE)[1]
                self.assertAlmostEqual(
                    variance / scale / scale / base_variance, 1.0, delta=1e-5
                )

    def test_unrepresentable_variance_is_infinite_not_an_exception(self) -> None:
        """Beyond ``1e154`` the variance exceeds the floats; the deviation does not."""
        model = fit(1e200)
        mean, variance = model.predict_with_variance(PROBE)
        self.assertEqual(variance, math.inf)
        self.assertTrue(math.isfinite(mean))
        self.assertTrue(math.isfinite(model.predict_with_standard_deviation(PROBE)[1]))

    def test_log_likelihood_differs_by_the_jacobian(self) -> None:
        """``log p`` in original units is the unit value minus ``n log s``."""
        for scale in (1e-300, 1e-100, 1e100, 1e300):
            with self.subTest(scale=scale):
                expected = self.base.log_marginal_likelihood - len(XS) * math.log(scale)
                got = fit(scale).log_marginal_likelihood
                self.assertAlmostEqual(got, expected, delta=1e-6 * abs(expected))

    def test_leave_one_out_scales(self) -> None:
        """Leave-one-out means scale and the relative error does not."""
        base = self.base.leave_one_out()
        for scale in (1e-300, 1e-100, 1e100, 1e300):
            with self.subTest(scale=scale):
                loo = fit(scale).leave_one_out()
                self.assertAlmostEqual(
                    loo.relative_error / base.relative_error, 1.0, delta=1e-4
                )
                for got, want in zip(loo.means, base.means, strict=True):
                    self.assertAlmostEqual(got / scale, want, delta=1e-6)

    def test_hyperparameters_are_in_original_units(self) -> None:
        """The signal variance scales with ``s^2`` where that is representable."""
        base = self.base.hyperparameters.signal_variance
        for scale in (1e-100, 1e100):
            with self.subTest(scale=scale):
                got = fit(scale).hyperparameters.signal_variance
                self.assertAlmostEqual(got / scale / scale / base, 1.0, delta=1e-5)

    def test_constant_values_only_when_equal(self) -> None:
        """Equal values are constant at every scale; distinct ones never are."""
        for scale in (1e-300, 1.0, 1e300):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "constant"):
                    fit_gaussian_process(XS, [scale] * len(XS), seed=1)
                spaced = [scale * (1.0 + 2.0**-40 * i) for i in range(len(XS))]
                self.assertIsInstance(
                    fit_gaussian_process(XS, spaced, seed=1, restarts=1),
                    GaussianProcessRegression,
                )

    def test_values_near_the_float_limit_are_refused_by_name(self) -> None:
        """A deviation beyond the float range (about ``1.8e308``) is a ValueError."""
        values = [-1.7e308, 1.7e308] * 4
        with self.assertRaisesRegex(ValueError, "too large"):
            fit_gaussian_process(XS, values, seed=1)

    def test_unit_scale_fit_is_unchanged(self) -> None:
        """Unit-scale outputs are standardized by their ordinary mean and deviation."""
        mean = math.fsum(BASE_VALUES) / len(BASE_VALUES)
        variance = math.fsum((v - mean) ** 2 for v in BASE_VALUES) / (
            len(BASE_VALUES) - 1
        )
        self.assertEqual(self.base.output_mean, mean)
        self.assertAlmostEqual(self.base.output_scale, math.sqrt(variance), delta=1e-15)


class InputScaleRefusal(unittest.TestCase):
    """Inputs outside the length-scale box are refused before optimizing."""

    def test_extreme_spreads_name_the_spread(self) -> None:
        """Spreads of ``1e-200`` and ``1e200`` give a ValueError naming the box."""
        for x_scale in (1e-200, 1e-12, 1e12, 1e200):
            with self.subTest(x_scale=x_scale):
                with mock.patch.object(gaussian_process, "minimize_bfgs") as search:
                    with self.assertRaisesRegex(ValueError, "spread.*length-scale box"):
                        fit(1.0, x_scale)
                search.assert_not_called()

    def test_regularized_fit_is_refused_alike(self) -> None:
        """The same refusal holds with a regularization."""
        with self.assertRaisesRegex(ValueError, "spread"):
            fit(1.0, 1e-200, regularization=GaussianProcessRegularization())

    def test_neighbouring_scales_still_fit(self) -> None:
        """Spreads from ``1e-9`` to ``1e9`` fit and predict as at unit scale."""
        base = fit(1.0).predict(PROBE)
        for x_scale in (1e-9, 1e-3, 1e3, 1e9):
            with self.subTest(x_scale=x_scale):
                model = fit(1.0, x_scale)
                self.assertAlmostEqual(
                    model.predict((x_scale * PROBE[0],)), base, delta=1e-3
                )

    def test_supplied_start_is_left_to_its_own_check(self) -> None:
        """A user-supplied start inside the box is not refused for the spread."""
        model = fit(1.0, 1e-12, initial_log_parameters=(0.0, -20.0), optimize=False)
        self.assertIsInstance(model, GaussianProcessRegression)


class FitToModelScale(unittest.TestCase):
    """``fit_gaussian_process_to_model`` shares the behaviour."""

    @staticmethod
    def _model(output_scale: float, input_sd: float = 1.0) -> ProbabilisticModel:
        """Return a two-input model whose output is multiplied by ``output_scale``."""
        inputs = JointInput.independent(
            RandomInput("x1", Normal(0.0, input_sd)),
            RandomInput("x2", Normal(0.0, input_sd)),
        )

        def forward(p):  # type: ignore[no-untyped-def]
            """Smooth response of the two inputs."""
            u, v = p["x1"] / input_sd, p["x2"] / input_sd
            return {"y": output_scale * (math.sin(u) + 0.5 * math.sin(v) * u)}

        return ProbabilisticModel(
            inputs, forward, (QuantityOfInterest("y", "response"),), name="m"
        )

    def test_output_scale_is_equivariant(self) -> None:
        """A model output of size ``1e300`` predicts ``1e300`` times the unit fit."""
        unit = fit_gaussian_process_to_model(
            self._model(1.0), size=12, seed=2, restarts=1
        )
        huge = fit_gaussian_process_to_model(
            self._model(1e300), size=12, seed=2, restarts=1
        )
        point = (0.3, -0.2)
        self.assertAlmostEqual(
            huge.predict(point) / 1e300 / unit.predict(point), 1.0, delta=1e-5
        )

    def test_input_spread_is_refused(self) -> None:
        """Inputs with standard deviation ``1e-200`` are refused with the spread."""
        with self.assertRaisesRegex(ValueError, "spread"):
            fit_gaussian_process_to_model(
                self._model(1.0, 1e-200), size=12, seed=2, restarts=1
            )

    def test_stream_argument_still_accepted(self) -> None:
        """A stream seed is accepted as before."""
        model = fit_gaussian_process_to_model(
            self._model(1.0), size=10, seed=RandomStream(5), restarts=1
        )
        self.assertIsInstance(model, GaussianProcessRegression)


if __name__ == "__main__":
    unittest.main()
