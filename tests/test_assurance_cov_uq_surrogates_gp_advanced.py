"""Boundary tests for the guard branches of ``uq.surrogates.gp_advanced``.

Refusals are asserted by exception type and a fragment of the message that
names the reason. Positive cases use independent facts: the Matern-3/2
derivative blocks are compared with central differences of the library's own
kernel (error of order ``h^2`` for the step ``h = 1e-6``, far below the stated
tolerances) and with the closed form ``3 sigma^2 / ell^2`` of the gradient
variance at zero distance; the extra variance of a noisy sparse prediction is
the noise variance; and the stopping rule of the heteroscedastic fit reports
``converged`` whenever the relative likelihood change is within the tolerance.
"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.uq.surrogates import kernel_value
from uncertis.uq.surrogates.gp_advanced import (
    LinearKernel,
    PeriodicKernel,
    ProductKernel,
    RationalQuadraticKernel,
    StationaryKernel,
    SumKernel,
    WhiteKernel,
    _bounded_hits,
    _theta_names_at_bound,
    derivative_kernel_blocks,
    fit_derivative_gp,
    fit_heteroscedastic_gp,
    fit_kernel_gp,
    fit_multi_output_gp,
    fit_sparse_gp,
)

SE = "squared_exponential"
_KERNEL = StationaryKernel(SE, 1.0, (0.5,))
_POINTS = [(i / 5.0,) for i in range(8)]
_VALUES = [math.sin(3.0 * p[0]) for p in _POINTS]


class KernelGuardTests(unittest.TestCase):
    """Validation inside the kernel classes."""

    def test_stationary_kernel_fields_are_checked(self) -> None:
        """An unknown name and an empty length-scale tuple are refused."""
        with self.assertRaisesRegex(ValueError, "name must be one of"):
            StationaryKernel("bogus", 1.0, (1.0,))
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            StationaryKernel(SE, 1.0, ())

    def test_inputs_must_have_the_kernel_dimension(self) -> None:
        """A two-dimensional input against a one-dimensional kernel is refused."""
        with self.assertRaisesRegex(ValueError, "one entry per length scale"):
            _KERNEL.evaluate((0.0, 1.0), (0.0,))
        for kernel in (PeriodicKernel(), RationalQuadraticKernel(), LinearKernel()):
            with self.subTest(kernel=type(kernel).__name__):
                with self.assertRaisesRegex(ValueError, "equal dimension"):
                    kernel.evaluate((0.0, 1.0), (0.0,))

    def test_log_parameters_outside_the_box_are_refused(self) -> None:
        """exp(20) is outside the box |theta| <= 15."""
        with self.assertRaisesRegex(ValueError, "left the box"):
            _KERNEL.with_log_parameters((20.0, 0.0))

    def test_product_with_a_non_kernel_is_not_implemented(self) -> None:
        """``kernel * 2.0`` is a TypeError (the operator returns NotImplemented)."""
        self.assertIs(_KERNEL.__mul__(2.0), NotImplemented)
        with self.assertRaises(TypeError):
            _KERNEL * 2.0  # type: ignore[operator]

    def test_composite_kernels_need_kernel_operands(self) -> None:
        """Strings are not operands, and a white factor is refused."""
        with self.assertRaisesRegex(TypeError, "operands must be Kernel"):
            SumKernel("a", _KERNEL)  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "operands must be Kernel"):
            ProductKernel(_KERNEL, "b")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "cannot be a factor"):
            ProductKernel(_KERNEL, WhiteKernel(1.0))

    def test_bound_names_mark_lower_and_upper_hits(self) -> None:
        """A value at -15 is a lower hit and one at +15 an upper hit."""
        hits = _theta_names_at_bound((-15.0, 15.0, 0.0), ("a", "b", "c"), 15.0)
        self.assertEqual(hits, ("a:lower", "b:upper"))
        self.assertEqual(
            _bounded_hits((0.0, -1.0), ("a", "b"), [(-1.0, 0.0), (-3.0, -1.0)]),
            ("a:upper", "b:upper"),
        )


class KernelFitGuardTests(unittest.TestCase):
    """Argument checks of the composite-kernel GP fit."""

    def test_restarts_must_be_an_integer(self) -> None:
        """A float restart count is a TypeError."""
        with self.assertRaisesRegex(TypeError, "restarts must be an integer"):
            fit_kernel_gp(_POINTS, _VALUES, _KERNEL, restarts=2.5)  # type: ignore[arg-type]

    def test_points_must_be_non_empty_and_equally_long(self) -> None:
        """No points, zero-dimensional points, and ragged points are refused."""
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            fit_kernel_gp([], [], _KERNEL)
        with self.assertRaisesRegex(ValueError, "equally long"):
            fit_kernel_gp([(), ()], [1.0, 2.0], _KERNEL)
        with self.assertRaisesRegex(ValueError, "equally long"):
            fit_kernel_gp([(0.0,), (1.0, 2.0)], [1.0, 2.0], _KERNEL)

    def test_values_must_pair_with_points(self) -> None:
        """One value fewer than points is refused."""
        with self.assertRaisesRegex(ValueError, "at least two points"):
            fit_kernel_gp(_POINTS, _VALUES[:-1], _KERNEL)

    def test_noise_variances_must_be_non_negative_and_one_per_point(self) -> None:
        """A short list and a negative entry are refused."""
        with self.assertRaisesRegex(ValueError, "one per point"):
            fit_kernel_gp(_POINTS, _VALUES, _KERNEL, noise_variances=[0.1] * 7)
        with self.assertRaisesRegex(ValueError, "one per point"):
            fit_kernel_gp(_POINTS, _VALUES, _KERNEL, noise_variances=[-0.1] * 8)

    def test_log_bounds_must_be_ordered_and_contain_the_start(self) -> None:
        """Reversed bounds and a start outside the box are refused."""
        with self.assertRaisesRegex(ValueError, "log_bounds must satisfy"):
            fit_kernel_gp(
                _POINTS, _VALUES, _KERNEL, log_bounds=[(1.0, 0.0), (0.0, 1.0)]
            )
        with self.assertRaisesRegex(ValueError, "strictly inside log_bounds"):
            fit_kernel_gp(
                _POINTS, _VALUES, _KERNEL, log_bounds=[(1.0, 2.0), (0.5, 1.0)]
            )

    def test_prediction_needs_the_training_dimension(self) -> None:
        """A two-dimensional query on a one-dimensional fit is refused."""
        fit = fit_kernel_gp(_POINTS, _VALUES, _KERNEL, optimize=False)
        with self.assertRaisesRegex(ValueError, "training input dimension"):
            fit.predict_with_variance((0.1, 0.2))


class DerivativeGpGuardTests(unittest.TestCase):
    """Matern-3/2 derivative blocks and the derivative GP checks."""

    def test_matern32_blocks_match_finite_differences(self) -> None:
        """Value, gradient and Hessian blocks of the Matern-3/2 kernel.

        The value equals the kernel; the gradient block is the central
        difference of the kernel in x (step 1e-6, error about 1e-11); the
        Hessian block is the central difference of the gradient block in y.
        """
        x, y = (0.3, 0.1), (0.9, -0.2)
        scales, signal = (0.7, 1.3), 1.7
        blocks = derivative_kernel_blocks("matern32", x, y, scales, signal)
        self.assertAlmostEqual(
            blocks.value / kernel_value("matern32", x, y, scales, signal),
            1.0,
            delta=1e-12,
        )
        h = 1e-6
        for i in range(2):
            up, down = list(x), list(x)
            up[i] += h
            down[i] -= h
            numeric = (
                kernel_value("matern32", up, y, scales, signal)
                - kernel_value("matern32", down, y, scales, signal)
            ) / (2.0 * h)
            self.assertAlmostEqual(blocks.gradient_x[i], numeric, delta=1e-8)
        for j in range(2):
            up, down = list(y), list(y)
            up[j] += h
            down[j] -= h
            upper = derivative_kernel_blocks("matern32", x, up, scales, signal)
            lower = derivative_kernel_blocks("matern32", x, down, scales, signal)
            for i in range(2):
                numeric = (upper.gradient_x[i] - lower.gradient_x[i]) / (2.0 * h)
                self.assertAlmostEqual(blocks.hessian[i][j], numeric, delta=1e-7)

    def test_matern32_gradient_variance_at_zero_distance(self) -> None:
        """cov(f'(x), f'(x)) = 3 sigma^2 / ell^2 = 3 * 2 / 0.25 = 24."""
        blocks = derivative_kernel_blocks("matern32", (0.2,), (0.2,), (0.5,), 2.0)
        self.assertAlmostEqual(blocks.hessian[0][0], 24.0, delta=1e-12)

    def test_unknown_kernel_name_is_refused(self) -> None:
        """A name outside the three supported families is refused."""
        with self.assertRaisesRegex(ValueError, "kernel must be one of"):
            derivative_kernel_blocks("bogus", (0.1,), (0.2,), (1.0,), 1.0)

    def test_block_inputs_need_the_scale_dimension(self) -> None:
        """Two-dimensional points with one length scale are refused."""
        with self.assertRaisesRegex(ValueError, "one entry per length scale"):
            derivative_kernel_blocks("matern32", (0.1,), (0.2, 0.3), (1.0,), 1.0)

    def test_derivative_gp_input_checks(self) -> None:
        """Short values, bad gradient shapes, constant data, and bad scales."""
        nodes = [(0.0,), (0.5,), (1.0,)]
        with self.assertRaisesRegex(ValueError, "at least two points"):
            fit_derivative_gp(nodes, [0.0, 1.0], kernel=SE)
        with self.assertRaisesRegex(ValueError, "must match the input dimension"):
            fit_derivative_gp(nodes, [0.0, 1.0, 0.0], [(0.0, 0.1)], [(1.0,)], kernel=SE)
        with self.assertRaisesRegex(ValueError, "must match the input dimension"):
            fit_derivative_gp(nodes, [0.0, 1.0, 0.0], [(0.0,)], [(1.0, 2.0)], kernel=SE)
        with self.assertRaisesRegex(ValueError, "values are constant"):
            fit_derivative_gp(nodes, [1.0, 1.0, 1.0], kernel=SE)
        with self.assertRaisesRegex(ValueError, "input 0 is constant"):
            fit_derivative_gp([(0.5,)] * 3, [0.0, 1.0, 0.0], kernel=SE)
        with self.assertRaisesRegex(ValueError, "one per input"):
            fit_derivative_gp(
                nodes, [0.0, 1.0, 0.0], kernel=SE, initial_length_scales=(0.5, 0.6)
            )
        with self.assertRaisesRegex(ValueError, "one per input"):
            fit_derivative_gp(
                nodes, [0.0, 1.0, 0.0], kernel=SE, initial_length_scales=(-0.5,)
            )

    def test_prediction_needs_the_training_dimension(self) -> None:
        """Value and gradient predictions refuse a two-dimensional query."""
        fit = fit_derivative_gp(
            [(0.0,), (0.5,), (1.0,)],
            [0.0, 1.0, 0.0],
            kernel="matern32",
            optimize=False,
            initial_length_scales=(0.5,),
        )
        with self.assertRaisesRegex(ValueError, "training input dimension"):
            fit.predict_with_variance((0.1, 0.2))
        with self.assertRaisesRegex(ValueError, "training input dimension"):
            fit.predict_gradient((0.1, 0.2))


class SparseGpGuardTests(unittest.TestCase):
    """Argument checks and noisy prediction of the sparse GP."""

    @classmethod
    def setUpClass(cls) -> None:
        """Draw 21 noisy samples of a sine with a fixed seed."""
        generator = random.Random(2)
        cls.points = [(i / 10.0,) for i in range(21)]
        cls.values = [
            math.sin(3.0 * p[0]) + 0.05 * generator.gauss(0.0, 1.0) for p in cls.points
        ]

    def test_argument_checks(self) -> None:
        """A non-kernel, short values, and constant values are refused."""
        with self.assertRaisesRegex(TypeError, "kernel must be a Kernel"):
            fit_sparse_gp(self.points, self.values, "k", num_inducing=5)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "at least two points"):
            fit_sparse_gp(self.points, self.values[:-1], _KERNEL, num_inducing=5)
        with self.assertRaisesRegex(ValueError, "values are constant"):
            fit_sparse_gp(self.points, [1.0] * 21, _KERNEL, num_inducing=5)

    def test_noisy_prediction_adds_exactly_the_noise_variance(self) -> None:
        """Predicting a new observation adds sigma_n^2 = 0.01 to the variance."""
        fit = fit_sparse_gp(
            self.points,
            self.values,
            _KERNEL,
            num_inducing=5,
            optimize=False,
            noise_variance=0.01,
            estimate_noise=False,
        )
        plain = fit.predict_with_variance((0.33,))
        noisy = fit.predict_with_variance((0.33,), include_noise=True)
        self.assertEqual(plain[0], noisy[0])
        self.assertAlmostEqual(noisy[1] - plain[1], 0.01, delta=1e-12)


class HeteroscedasticGuardTests(unittest.TestCase):
    """Argument checks and stopping rule of the heteroscedastic fit."""

    @classmethod
    def setUpClass(cls) -> None:
        """Draw 21 noisy samples of a sine with a fixed seed."""
        generator = random.Random(2)
        cls.points = [(i / 10.0,) for i in range(21)]
        cls.values = [
            math.sin(3.0 * p[0]) + 0.05 * generator.gauss(0.0, 1.0) for p in cls.points
        ]

    def test_noise_kernel_must_be_a_kernel(self) -> None:
        """A string noise kernel is a TypeError."""
        with self.assertRaisesRegex(TypeError, "noise_kernel must be a Kernel"):
            fit_heteroscedastic_gp(
                self.points,
                self.values,
                _KERNEL,
                noise_kernel="k",  # type: ignore[arg-type]
            )

    def test_constant_input_has_no_default_noise_kernel(self) -> None:
        """Without a noise kernel the input widths set its length scale."""
        with self.assertRaisesRegex(ValueError, "constant across"):
            fit_heteroscedastic_gp([(0.5,)] * 21, self.values, _KERNEL)

    def test_loose_tolerance_stops_with_convergence(self) -> None:
        """A tolerance of 1e6 is met by the first likelihood change.

        |rho| = |L_1 - L_0| / (1 + |L_0|) cannot exceed 1e6 for these data, and
        rho < -1e6 is impossible, so the rule must report ``converged``.
        """
        fit = fit_heteroscedastic_gp(
            self.points,
            self.values,
            _KERNEL,
            noise_kernel=StationaryKernel(SE, 1.0, (1.0,)),
            max_iterations=6,
            tolerance=1e6,
        )
        self.assertTrue(fit.converged)
        self.assertEqual(fit.stop_reason, "converged")

    def test_few_iterations_are_reported_as_not_converged(self) -> None:
        """Three alternations with the default tolerance stop on the limit."""
        fit = fit_heteroscedastic_gp(
            self.points, self.values, _KERNEL, max_iterations=3, tolerance=1e-12
        )
        self.assertFalse(fit.converged)
        self.assertEqual(fit.stop_reason, "max_iterations")


class MultiOutputGuardTests(unittest.TestCase):
    """Argument checks and the fixed-noise path of the multi-output GP."""

    def setUp(self) -> None:
        """Two outputs on slightly shifted grids."""
        self.inputs = [
            [(i / 6.0,) for i in range(7)],
            [(i / 6.0 + 0.05,) for i in range(6)],
        ]
        self.values = [
            [math.sin(3.0 * p[0]) for p in self.inputs[0]],
            [0.8 * math.sin(3.0 * p[0]) for p in self.inputs[1]],
        ]

    def test_each_output_needs_two_paired_samples(self) -> None:
        """A one-sample output and a length mismatch are refused."""
        with self.assertRaisesRegex(ValueError, "equally many inputs and values"):
            fit_multi_output_gp(
                [self.inputs[0], self.inputs[1][:1]],
                [self.values[0], self.values[1][:1]],
                _KERNEL,
            )
        with self.assertRaisesRegex(ValueError, "equally many inputs and values"):
            fit_multi_output_gp(
                self.inputs, [self.values[0], self.values[1][:-1]], _KERNEL
            )

    def test_outputs_must_share_the_input_dimension(self) -> None:
        """A two-dimensional second output is refused."""
        with self.assertRaisesRegex(ValueError, "share the input dimension"):
            fit_multi_output_gp(
                [self.inputs[0], [(0.0, 0.0)] * 3],
                [self.values[0], [1.0, 2.0, 3.0]],
                _KERNEL,
            )

    def test_fixed_noise_is_the_given_noise(self) -> None:
        """With estimate_noise=False both noises equal the start value 0.02."""
        fit = fit_multi_output_gp(
            self.inputs,
            self.values,
            _KERNEL,
            restarts=1,
            max_iterations=5,
            estimate_noise=False,
            initial_noise_variance=0.02,
        )
        self.assertEqual(fit.noise_variances, (0.02, 0.02))

    def test_estimated_noise_is_returned_positive(self) -> None:
        """With estimate_noise=True each fitted noise variance is positive."""
        fit = fit_multi_output_gp(
            self.inputs, self.values, _KERNEL, restarts=1, max_iterations=5
        )
        self.assertEqual(len(fit.noise_variances), 2)
        self.assertTrue(all(v > 0.0 for v in fit.noise_variances))

    def test_best_of_several_starts_is_not_worse_than_the_first(self) -> None:
        """The returned evidence is the maximum over the starts.

        The first start is shared by every restart count, so the evidence with
        five starts cannot be below the evidence with one start.
        """
        options = {"max_iterations": 5, "seed": 3}
        one = fit_multi_output_gp(
            self.inputs, self.values, _KERNEL, restarts=1, **options
        )
        five = fit_multi_output_gp(
            self.inputs, self.values, _KERNEL, restarts=5, **options
        )
        self.assertGreaterEqual(
            five.log_marginal_likelihood, one.log_marginal_likelihood
        )

    def test_singular_matrix_at_every_start_is_reported(self) -> None:
        """Four identical inputs with a 1e-300 nugget and noise never factor."""
        same = [[(0.5,)] * 4, [(0.5,)] * 4]
        with self.assertRaisesRegex(
            ValueError, "no start produced a positive-definite"
        ):
            fit_multi_output_gp(
                same,
                [[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]],
                _KERNEL,
                nugget=1e-300,
                estimate_noise=False,
                initial_noise_variance=1e-300,
                restarts=2,
                max_iterations=3,
            )


if __name__ == "__main__":
    unittest.main()
