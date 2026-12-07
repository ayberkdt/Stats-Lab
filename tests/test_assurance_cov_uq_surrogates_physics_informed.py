"""Boundary tests for the guard branches of ``uq.surrogates.physics_informed``.

Refusals are asserted by exception type and a fragment of the message that
names the reason. Positive cases use independent facts: the second derivative
of a trained network equals the central difference of its first derivative;
weight decay shrinks the trained weights; the physics-only model of a hybrid
comparison has the root-mean-square error of the physics function on the test
set computed directly; a sparse regression stopped after one round reports
``converged = False`` although its active set is already the exact one.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence
from typing import Any

from uncertis.uq.surrogates.physics_informed import (
    DeepONetDataset,
    PINNCondition,
    PINNLossWeights,
    antiderivative_dataset,
    compare_physics_ml_hybrid,
    deeponet_relative_error,
    distill_sparse_regression,
    fit_deeponet,
    fit_hybrid_ode,
    fit_pinn_1d,
    fit_residual_hybrid,
)


def _decay_residual(t: Any, u: Any, du: Any, d2u: Any, theta: Any) -> Any:
    """Return the residual of ``u' = -1.5 u``."""
    return du + 1.5 * u


def _physics_rhs(t: Any, y: Any, theta: Any) -> list[Any]:
    """Return a lightly damped oscillator right-hand side."""
    return [y[1], -y[0] - 0.1 * y[1]]


_GOOD: dict[str, Any] = {
    "conditions": [PINNCondition(0.0, 1.0)],
    "hidden": (3,),
    "collocation_points": 4,
    "max_iterations": 3,
    "seed": 1,
}


class PinnGuardTests(unittest.TestCase):
    """Refusals of the one-dimensional PINN fit."""

    def _fit(self, **override: Any) -> Any:
        """Fit the decay problem with the small default options and overrides."""
        options = {**_GOOD, **override}
        return fit_pinn_1d(_decay_residual, (0.0, 1.0), **options)

    def test_collocation_count_must_be_a_positive_int(self) -> None:
        """A float count is a TypeError and zero is a ValueError."""
        with self.assertRaisesRegex(TypeError, "collocation_points must be an int"):
            self._fit(collocation_points=2.5)
        with self.assertRaisesRegex(ValueError, "must be a positive integer"):
            self._fit(collocation_points=0)

    def test_data_times_must_be_a_sequence_of_numbers(self) -> None:
        """A string is not a sequence of real numbers."""
        with self.assertRaisesRegex(TypeError, "data_times must be a sequence"):
            self._fit(data_times="abc", data_values=[1.0])

    def test_conditions_must_be_pinn_conditions(self) -> None:
        """A bare string in the condition list is refused and indexed."""
        with self.assertRaisesRegex(TypeError, r"conditions\[0\] must be a PINNCond"):
            self._fit(conditions=["x"])

    def test_condition_weight_must_not_be_negative(self) -> None:
        """A negative condition weight would reward violating the condition."""
        with self.assertRaisesRegex(ValueError, "weight must be non-negative"):
            self._fit(conditions=[PINNCondition(0.0, 1.0, weight=-1.0)])

    def test_loss_weights_must_have_the_right_type(self) -> None:
        """A string is not a PINNLossWeights."""
        with self.assertRaisesRegex(TypeError, "weights must be a PINNLossWeights"):
            self._fit(weights="w")

    def test_gradient_tolerance_must_be_positive(self) -> None:
        """A zero tolerance can never be met."""
        with self.assertRaisesRegex(ValueError, "gradient_tolerance must be positive"):
            self._fit(gradient_tolerance=0.0)

    def test_overflowing_residual_is_reported_not_trained(self) -> None:
        """A residual that overflows to inf gives a non-finite start loss."""

        def overflowing(t: Any, u: Any, du: Any, d2u: Any, theta: Any) -> Any:
            """Return a residual of size 1e400 (inf in double precision)."""
            return du * 1e200 * 1e200

        with self.assertRaisesRegex(ValueError, "non-finite loss or gradient"):
            fit_pinn_1d(overflowing, (0.0, 1.0), **_GOOD)

    def test_derivative_order_and_consistency(self) -> None:
        """Order 3 is refused; order 2 is the derivative of order 1.

        The central difference of the first derivative with step 1e-5 differs
        from the exact second derivative by about h^2 u''' / 6 ~ 1e-10, so the
        comparison tolerance 1e-6 is safe by four orders.
        """
        result = self._fit(weights=PINNLossWeights())
        with self.assertRaisesRegex(ValueError, "order must be 1 or 2"):
            result.derivative(0.5, 3)
        h = 1e-5
        numeric = (result.derivative(0.5 + h, 1) - result.derivative(0.5 - h, 1)) / (
            2.0 * h
        )
        self.assertAlmostEqual(result.derivative(0.5, 2), numeric, delta=1e-6)


class HybridOdeGuardTests(unittest.TestCase):
    """Refusals and weight decay of the hybrid ODE fit."""

    def setUp(self) -> None:
        """Provide a three-point trajectory and the small default options."""
        self.times = [0.0, 0.2, 0.4]
        self.data = [[(1.0, 0.0), (0.9, -0.1), (0.7, -0.2)]]
        self.options: dict[str, Any] = {
            "correction_components": (1,),
            "hidden": (2,),
            "max_iterations": 2,
        }

    def test_two_times_are_the_minimum(self) -> None:
        """A single time has no step."""
        with self.assertRaisesRegex(ValueError, "at least two entries"):
            fit_hybrid_ode(_physics_rhs, [0.0], self.data, **self.options)

    def test_a_trajectory_is_required(self) -> None:
        """An empty list of trajectories is refused."""
        with self.assertRaisesRegex(ValueError, "at least one trajectory"):
            fit_hybrid_ode(_physics_rhs, self.times, [], **self.options)

    def test_states_must_have_one_length(self) -> None:
        """A state of one entry among states of two is refused."""
        ragged = [[(1.0, 0.0), (0.9,), (0.7, -0.2)]]
        with self.assertRaisesRegex(ValueError, "same length"):
            fit_hybrid_ode(_physics_rhs, self.times, ragged, **self.options)

    def test_states_must_not_be_empty(self) -> None:
        """Zero-dimensional states carry nothing to fit."""
        with self.assertRaisesRegex(ValueError, "states must not be empty"):
            fit_hybrid_ode(_physics_rhs, self.times, [[(), (), ()]], **self.options)

    def test_component_indices_must_be_non_negative_ints(self) -> None:
        """A negative index and a bool are refused."""
        for bad in ((-1,), (True,)):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "non-negative integers"):
                    fit_hybrid_ode(
                        _physics_rhs,
                        self.times,
                        self.data,
                        correction_components=bad,  # type: ignore[arg-type]
                        hidden=(2,),
                    )

    def test_regularization_and_tolerance_ranges(self) -> None:
        """Negative decay, negative output scale, and zero tolerance are refused."""
        with self.assertRaisesRegex(ValueError, "weight_decay must be non-negative"):
            fit_hybrid_ode(
                _physics_rhs, self.times, self.data, weight_decay=-1.0, **self.options
            )
        with self.assertRaisesRegex(ValueError, "output_scale must be non-negative"):
            fit_hybrid_ode(
                _physics_rhs, self.times, self.data, output_scale=-1.0, **self.options
            )
        with self.assertRaisesRegex(ValueError, "gradient_tolerance must be positive"):
            fit_hybrid_ode(
                _physics_rhs,
                self.times,
                self.data,
                gradient_tolerance=0.0,
                **self.options,
            )

    def test_weight_decay_shrinks_the_trained_weights(self) -> None:
        """Penalizing the squared weights leaves a smaller weight norm.

        Measured squared norms are 2.5 without and 2e-4 with decay 0.5, a
        factor of 1e4; the test asks only for a factor of ten.
        """
        plain = fit_hybrid_ode(
            _physics_rhs, self.times, self.data, weight_decay=0.0, **self.options
        )
        decayed = fit_hybrid_ode(
            _physics_rhs, self.times, self.data, weight_decay=0.5, **self.options
        )
        plain_norm = sum(w * w for w in plain.parameters)
        decayed_norm = sum(w * w for w in decayed.parameters)
        self.assertLess(10.0 * decayed_norm, plain_norm)


class SparseDistillationGuardTests(unittest.TestCase):
    """Refusals and the round limit of the sparse regression."""

    def setUp(self) -> None:
        """Provide the exact linear target y = 2 x on twelve points."""
        self.grid = [(i / 5.0,) for i in range(12)]
        self.targets = [2.0 * g[0] for g in self.grid]

    def test_one_round_prunes_but_does_not_declare_convergence(self) -> None:
        """Cubic library, target 2x, one round allowed.

        The first fit gives (0, 2, 0, 0) up to rounding; the three zero terms
        fall below the threshold and are pruned, which changes the active set,
        so one round cannot confirm convergence.
        """
        fit = distill_sparse_regression(self.grid, self.targets, max_rounds=1)
        self.assertFalse(fit.converged)
        self.assertEqual(fit.rounds, 1)
        self.assertEqual(fit.active, (1,))
        self.assertAlmostEqual(fit.coefficients[1], 2.0, places=10)

    def test_enough_rounds_confirm_convergence(self) -> None:
        """The second round keeps the same active set and converges."""
        fit = distill_sparse_regression(self.grid, self.targets)
        self.assertTrue(fit.converged)
        self.assertEqual(fit.rounds, 2)

    def test_ragged_rows_are_refused(self) -> None:
        """Rows of different length have no common library."""
        rows = [(0.0,), (1.0, 0.0)] * 6
        with self.assertRaisesRegex(ValueError, "same positive length"):
            distill_sparse_regression(rows, [0.0] * 12)

    def test_variable_names_must_match_the_input_dimension(self) -> None:
        """Two names for one input are refused."""
        with self.assertRaisesRegex(ValueError, "one entry per input"):
            distill_sparse_regression(
                self.grid, self.targets, variable_names=("a", "b")
            )

    def test_evaluation_needs_the_training_dimension(self) -> None:
        """A two-dimensional point on a one-dimensional fit is refused."""
        fit = distill_sparse_regression(self.grid, self.targets)
        with self.assertRaisesRegex(ValueError, "wrong length"):
            fit.evaluate((1.0, 2.0))
        self.assertAlmostEqual(fit.evaluate((1.5,)), 3.0, places=10)


class ResidualHybridGuardTests(unittest.TestCase):
    """Refusals of the residual hybrid and the comparison report."""

    @classmethod
    def setUpClass(cls) -> None:
        """Draw small noisy data around a known truth with a fixed seed."""
        generator = random.Random(5)

        def truth(x: Sequence[float]) -> float:
            """Return the true response 2 x + 0.3 sin(3 x)."""
            return 2.0 * x[0] + 0.3 * math.sin(3.0 * x[0])

        def draw(n: int) -> tuple[list[list[float]], list[float]]:
            """Draw n noisy observations on [0, 2]."""
            xs = [[generator.uniform(0.0, 2.0)] for _ in range(n)]
            return xs, [truth(x) + 0.01 * generator.gauss(0.0, 1.0) for x in xs]

        cls.train = draw(12)
        cls.calibration = draw(12)
        cls.test = draw(20)

    @staticmethod
    def _physics(x: Sequence[float]) -> float:
        """Return the calibrated physics 2 x."""
        return 2.0 * x[0]

    def test_empty_training_set_is_refused(self) -> None:
        """No training row means no residual to learn."""
        with self.assertRaisesRegex(ValueError, "non-empty list of equal-length"):
            fit_residual_hybrid(self._physics, [], [], *self.calibration)

    def test_training_and_calibration_dimensions_must_agree(self) -> None:
        """Two-dimensional calibration inputs on one-dimensional training inputs."""
        with self.assertRaisesRegex(ValueError, "differ in dimension"):
            fit_residual_hybrid(
                self._physics,
                *self.train,
                [[0.0, 1.0]] * len(self.calibration[1]),
                self.calibration[1],
            )

    def test_comparison_needs_a_learner(self) -> None:
        """learner='none' leaves nothing to compare against physics."""
        with self.assertRaisesRegex(ValueError, "needs a learner"):
            compare_physics_ml_hybrid(
                self._physics,
                *self.train,
                *self.calibration,
                {"in": self.test},
                learner="none",
            )

    def test_comparison_needs_a_test_set(self) -> None:
        """An empty mapping of test sets is refused."""
        with self.assertRaisesRegex(ValueError, "test_sets must not be empty"):
            compare_physics_ml_hybrid(
                self._physics, *self.train, *self.calibration, {}, learner="gp"
            )

    def test_test_set_lengths_must_agree(self) -> None:
        """One output fewer than inputs is refused and the set is named."""
        short = (self.test[0], self.test[1][:-1])
        with self.assertRaisesRegex(ValueError, "test set 'in' has mismatched"):
            compare_physics_ml_hybrid(
                self._physics,
                *self.train,
                *self.calibration,
                {"in": short},
                learner="gp",
            )

    def test_report_lookup_and_the_physics_only_score(self) -> None:
        """The physics score is the rmse of the physics function on the test set.

        The relative tolerance 1e-12 covers the order of the summation.
        """
        report = compare_physics_ml_hybrid(
            self._physics,
            *self.train,
            *self.calibration,
            {"in": self.test},
            learner="gp",
            seed=1,
        )
        with self.assertRaises(KeyError):
            report.get("physics", "missing")
        expected = math.sqrt(
            math.fsum(
                (self._physics(x) - y) ** 2 for x, y in zip(*self.test, strict=True)
            )
            / len(self.test[1])
        )
        self.assertAlmostEqual(
            report.get("physics", "in").rmse / expected, 1.0, delta=1e-12
        )


class DeepOnetGuardTests(unittest.TestCase):
    """Refusals of the DeepONet fit and its error measure."""

    def setUp(self) -> None:
        """Provide a two-function antiderivative dataset."""
        self.data = antiderivative_dataset(2, seed=1)

    def test_target_rows_must_have_one_value_per_query(self) -> None:
        """A target row one value short is refused."""
        shorter = [row[:-1] for row in self.data.targets]
        with self.assertRaisesRegex(ValueError, "one value per query"):
            fit_deeponet(
                self.data.sensors,
                self.data.branch_inputs,
                self.data.queries,
                shorter,
                latent=2,
            )

    def test_learning_rate_must_be_positive(self) -> None:
        """A zero step size never moves."""
        with self.assertRaisesRegex(ValueError, "learning_rate must be positive"):
            fit_deeponet(
                self.data.sensors,
                self.data.branch_inputs,
                self.data.queries,
                self.data.targets,
                latent=2,
                learning_rate=0.0,
            )

    def test_relative_error_is_undefined_for_zero_targets(self) -> None:
        """The denominator sum G^2 is zero for an all-zero target set."""
        fit = fit_deeponet(
            self.data.sensors,
            self.data.branch_inputs,
            self.data.queries,
            self.data.targets,
            latent=2,
            branch_hidden=(2,),
            trunk_hidden=(2,),
            iterations=2,
        )
        zero = DeepONetDataset(
            self.data.sensors,
            self.data.queries,
            self.data.branch_inputs,
            tuple(tuple(0.0 for _ in row) for row in self.data.targets),
            self.data.coefficients,
        )
        with self.assertRaisesRegex(ValueError, "identically zero"):
            deeponet_relative_error(fit.model, zero)


if __name__ == "__main__":
    unittest.main()
