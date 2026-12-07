"""Guard branches of the instrument models: quantizer, responses, operators.

Refusals are checked for exception type and the reason in the message. Values
come from closed forms: the root of ``q^2 = 4`` on ``[0, 3]`` is 2, the root
of ``q = 2`` on ``[0, 4]`` is the midpoint of the first bisection bracket, the
exposure operator of weights ``(1/2, 1/2)`` averages neighbouring pairs, and
the covariance of two affine sensors is ``G S G + v 1 1' + diag(e)``. The
asymptotic log tail beyond 25 standard deviations is compared with
``log(erfc(z / sqrt 2) / 2)`` evaluated by ``mpmath``.

References:
    [EQ-MEAS-INST-001], [EQ-MEAS-INST-002], [EQ-MEAS-INST-003],
    [EQ-MEAS-INST-004], [EQ-MEAS-INST-005], [EQ-MEAS-INST-006].

"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement.signal import instruments
from uncertis.measurement.signal.instruments import (
    AffineResponse,
    Backlash,
    ExposureOperator,
    FirstOrderSensor,
    GaussianQuantizedChain,
    PolynomialResponse,
    Quantizer,
    affine_observation_covariance,
    dead_band,
    resolution_assessment,
    rotation_matrix,
    small_angle_rotation,
)

try:
    import mpmath
except ImportError:  # pragma: no cover - optional reference library
    mpmath = None


class AsymptoticTail(unittest.TestCase):
    """The log upper tail beyond 25 standard deviations uses a series."""

    def test_far_tail_matches_the_exact_value(self) -> None:
        """``log Q(z)`` for ``z = 25, 30, 40`` against ``log(erfc(z/sqrt 2)/2)``.

        The series stops after the ``105 / z^8`` term; the first omitted term
        is ``945 / z^10``, at most 1e-11 relative at ``z = 25``, so an absolute
        tolerance of 1e-10 on the logarithm is justified.
        """
        if mpmath is None:
            self.skipTest("mpmath is not installed")
        for z in (25.0, 30.0, 40.0):
            with self.subTest(z=z), mpmath.workdps(40):
                exact = mpmath.log(mpmath.erfc(mpmath.mpf(z) / mpmath.sqrt(2)) / 2)
                value = instruments._log_upper_tail(z)  # noqa: SLF001
                self.assertAlmostEqual(value, float(exact), delta=1e-10)

    def test_infinite_edge_has_zero_tail(self) -> None:
        """``Q(inf) = 0``, so its logarithm is ``-inf``."""
        self.assertEqual(instruments._log_upper_tail(math.inf), -math.inf)  # noqa: SLF001


class QuantizerGuards(unittest.TestCase):
    """The quantizer validates its construction and its noise levels."""

    def test_step_must_be_positive_and_finite(self) -> None:
        """Zero, negative, infinite and nan steps are refused."""
        for step in (0.0, -1.0, math.inf, math.nan):
            with (
                self.subTest(step=step),
                self.assertRaisesRegex(ValueError, "step must be positive and finite"),
            ):
                Quantizer(step)

    def test_code_range_must_be_ordered(self) -> None:
        """``code_min = 3`` above ``code_max = 2`` leaves no code."""
        with self.assertRaisesRegex(ValueError, "code_min must not exceed"):
            Quantizer(1.0, code_min=3, code_max=2)

    def test_negative_sigma_in_code_probabilities(self) -> None:
        """A negative standard deviation is refused."""
        with self.assertRaisesRegex(ValueError, "sigma must be non-negative"):
            Quantizer(1.0).code_probabilities(0.0, -1.0)

    def test_zero_sigma_gives_one_code(self) -> None:
        """Without noise the single code is the rounded value: 2.6 -> code 3."""
        self.assertEqual(Quantizer(1.0).code_probabilities(2.6, 0.0), {3: 1.0})

    def test_sigma_must_be_positive_for_likelihood_and_information(self) -> None:
        """The likelihood and the Fisher information need a positive sigma."""
        quantizer = Quantizer(1.0)
        with self.assertRaisesRegex(ValueError, "sigma must be positive"):
            quantizer.log_likelihood([0], 0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "sigma must be positive"):
            quantizer.fisher_information(0.0, -1.0)


class ResolutionGuards(unittest.TestCase):
    """The resolution assessment needs two readings and a positive step."""

    def test_two_readings_are_required(self) -> None:
        """One reading has no spread."""
        with self.assertRaisesRegex(ValueError, "at least two readings"):
            resolution_assessment([1.0], 0.1)

    def test_step_must_be_positive(self) -> None:
        """A zero or negative step is refused."""
        for step in (0.0, -0.1):
            with (
                self.subTest(step=step),
                self.assertRaisesRegex(ValueError, "step must be positive"),
            ):
                resolution_assessment([1.0, 2.0], step)


class ResponseGuards(unittest.TestCase):
    """Affine and polynomial responses report their calibrated range."""

    def test_extrapolation_without_a_range_is_false(self) -> None:
        """No calibrated range means no extrapolation can be flagged."""
        self.assertFalse(AffineResponse(2.0).extrapolated(1e9))
        bounded = AffineResponse(2.0, valid_range=(0.0, 1.0))
        self.assertTrue(bounded.extrapolated(1.5))
        self.assertFalse(bounded.extrapolated(0.5))

    def test_polynomial_inverse_on_a_bracketed_root(self) -> None:
        """``q^2 = 4`` on ``[0, 3]`` has the single root 2.

        The bisection stops at an interval of ``4e-16 max(1, |q|)``, so the
        root is exact to 1e-12.
        """
        response = PolynomialResponse((0.0, 0.0, 1.0), (0.0, 3.0))
        self.assertAlmostEqual(response.inverse(4.0), 2.0, delta=1e-12)
        self.assertAlmostEqual(response.inverse(1.0), 1.0, delta=1e-12)

    def test_polynomial_inverse_at_a_bisection_midpoint(self) -> None:
        """``q = 2`` on ``[0, 4]`` with one grid cell hits the root at once.

        The only bracket is ``(0, 4)`` and its midpoint 2 is the root, so the
        indication difference there is exactly zero.
        """
        response = PolynomialResponse((0.0, 1.0), (0.0, 4.0))
        self.assertEqual(response.inverse(2.0, grid=1), 2.0)

    def test_polynomial_inverse_with_a_root_on_a_grid_node(self) -> None:
        """A root at the last grid node (``q = 4``) is found as that node."""
        response = PolynomialResponse((0.0, 1.0), (0.0, 4.0))
        self.assertEqual(response.inverse(4.0, grid=4), 4.0)

    def test_polynomial_inverse_decreasing_branch(self) -> None:
        """``-q`` on ``[0, 4]``: the bracket changes from positive to negative."""
        response = PolynomialResponse((0.0, -1.0), (0.0, 4.0))
        self.assertAlmostEqual(response.inverse(-1.0), 1.0, delta=1e-12)


class NonlinearElementGuards(unittest.TestCase):
    """Dead band, backlash, rotations and the first-order sensor."""

    def test_dead_band_half_width_is_non_negative(self) -> None:
        """A negative half width is refused."""
        with self.assertRaisesRegex(ValueError, "half_width must be non-negative"):
            dead_band(1.0, -0.5)

    def test_backlash_width_is_non_negative(self) -> None:
        """A negative play is refused."""
        with self.assertRaisesRegex(ValueError, "width must be non-negative"):
            Backlash(-1.0, 0.0).run([1.0])

    def test_rotation_axis_needs_three_nonzero_components(self) -> None:
        """Two components and the zero axis are refused."""
        with self.assertRaisesRegex(ValueError, "three components"):
            rotation_matrix((1.0, 0.0), 0.5)
        with self.assertRaisesRegex(ValueError, "axis must be non-zero"):
            rotation_matrix((0.0, 0.0, 0.0), 0.5)

    def test_small_angle_rotation_needs_three_angles(self) -> None:
        """Two angles are refused."""
        with self.assertRaisesRegex(ValueError, "three components"):
            small_angle_rotation((0.1, 0.2))

    def test_first_order_sensor_needs_positive_tau_and_dt(self) -> None:
        """A zero or negative time constant or interval is refused."""
        for tau, dt in ((0.0, 1.0), (-1.0, 1.0), (1.0, 0.0)):
            with (
                self.subTest(tau=tau, dt=dt),
                self.assertRaisesRegex(ValueError, "tau and dt must be positive"),
            ):
                FirstOrderSensor(tau, dt).run([1.0])
            with self.subTest(tau=tau, dt=dt, quantity="hold_gain"):
                with self.assertRaisesRegex(ValueError, "tau and dt must be positive"):
                    self.assertIsNone(FirstOrderSensor(tau, dt).hold_gain)

    def test_hold_gain_is_one_minus_the_pole(self) -> None:
        """``1 - exp(-dt / tau)`` for ``tau = dt = 1`` is ``1 - exp(-1)``.

        The relative tolerance 1e-12 covers the rounding of ``expm1``.
        """
        sensor = FirstOrderSensor(1.0, 1.0)
        expected = 1.0 - math.exp(-1.0)
        self.assertAlmostEqual(sensor.hold_gain / expected, 1.0, delta=1e-12)


class ExposureOperatorGuards(unittest.TestCase):
    """The window operator validates its weights and shapes."""

    def test_weights_must_be_non_empty_and_non_negative(self) -> None:
        """Empty weights and a negative weight are refused."""
        for weights in ((), (1.5, -0.5)):
            with (
                self.subTest(weights=weights),
                self.assertRaisesRegex(ValueError, "non-empty and non-negative"),
            ):
                ExposureOperator(4, weights, 1)

    def test_weights_must_sum_to_one(self) -> None:
        """Weights summing to 0.9 are refused."""
        with self.assertRaisesRegex(ValueError, "sum to one"):
            ExposureOperator(4, (0.5, 0.4), 1)

    def test_stride_and_delay(self) -> None:
        """A zero stride and a negative delay are refused."""
        for stride, delay in ((0, 0), (1, -1)):
            with (
                self.subTest(stride=stride, delay=delay),
                self.assertRaisesRegex(ValueError, "stride must be positive"),
            ):
                ExposureOperator(4, (1.0,), stride, delay)

    def test_window_must_fit_in_the_input(self) -> None:
        """A window of three weights does not fit in two input samples."""
        with self.assertRaisesRegex(ValueError, "does not fit"):
            ExposureOperator(2, (0.5, 0.25, 0.25), 1)

    def test_apply_and_adjoint_check_lengths_and_are_adjoint(self) -> None:
        """Weights ``(1/2, 1/2)`` on four samples with stride 2 average pairs.

        ``A x = ((x0 + x1) / 2, (x2 + x3) / 2)``; the adjoint spreads each
        output half to its two samples, so ``<A x, y> = <x, A' y>`` holds.
        """
        op = ExposureOperator(4, (0.5, 0.5), 2)
        self.assertEqual(op.n_output, 2)
        with self.assertRaisesRegex(ValueError, "x has the wrong length"):
            op.apply([1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "y has the wrong length"):
            op.adjoint([1.0])
        x = [1.0, 3.0, 5.0, 9.0]
        y = [2.0, -1.0]
        self.assertEqual(op.apply(x), (2.0, 7.0))
        self.assertEqual(op.adjoint(y), (1.0, 1.0, -0.5, -0.5))
        left = sum(a * b for a, b in zip(op.apply(x), y, strict=True))
        right = sum(a * b for a, b in zip(x, op.adjoint(y), strict=True))
        self.assertEqual(left, right)


class SensorCovarianceGuards(unittest.TestCase):
    """The shared-offset covariance validates shapes and signs."""

    def test_covariance_must_be_square_of_the_sensor_count(self) -> None:
        """A 2 x 3 covariance for two sensors is refused."""
        with self.assertRaisesRegex(ValueError, "input_covariance must be n x n"):
            affine_observation_covariance(
                [1.0, 2.0], [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], 0.0, [0.0, 0.0]
            )

    def test_one_noise_variance_per_sensor(self) -> None:
        """One noise variance for two sensors is refused."""
        with self.assertRaisesRegex(ValueError, "one entry per sensor"):
            affine_observation_covariance(
                [1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], 0.0, [0.0]
            )

    def test_variances_must_be_non_negative(self) -> None:
        """A negative offset variance or noise variance is refused."""
        identity = [[1.0, 0.0], [0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "variances must be non-negative"):
            affine_observation_covariance([1.0, 2.0], identity, -0.1, [0.0, 0.0])
        with self.assertRaisesRegex(ValueError, "variances must be non-negative"):
            affine_observation_covariance([1.0, 2.0], identity, 0.0, [0.0, -0.1])

    def test_covariance_entries(self) -> None:
        """Gains (1, 2), identity input covariance, offset 0.5, noise (0.25, 0.5).

        Diagonal: ``g_i^2 + 0.5 + e_i`` gives 1.75 and 5.0; off-diagonal is
        the shared offset variance 0.5 since the inputs are uncorrelated.
        """
        cov = affine_observation_covariance(
            [1.0, 2.0], [[1.0, 0.0], [0.0, 1.0]], 0.5, [0.25, 0.5]
        )
        self.assertEqual(cov, ((1.75, 0.5), (0.5, 5.0)))


class LatentFitGuards(unittest.TestCase):
    """The latent fit refuses a chain that cannot carry information."""

    def test_zero_gain_carries_no_information(self) -> None:
        """With gain 0 every ``q`` gives the same codes."""
        chain = GaussianQuantizedChain(AffineResponse(0.0), 1.0, Quantizer(1.0))
        with self.assertRaisesRegex(ValueError, "zero gain carries no information"):
            chain.fit_latent([0, 1], (-1.0, 1.0))

    def test_codes_must_not_be_empty(self) -> None:
        """No codes, no likelihood."""
        chain = GaussianQuantizedChain(AffineResponse(1.0), 1.0, Quantizer(1.0))
        with self.assertRaisesRegex(ValueError, "codes must not be empty"):
            chain.fit_latent([], (-1.0, 1.0))


if __name__ == "__main__":
    unittest.main()
