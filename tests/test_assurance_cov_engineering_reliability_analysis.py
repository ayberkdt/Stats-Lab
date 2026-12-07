"""Validation exits of the reliability analysis records and estimators.

The expected values are hand derivations. For importance weights ``w`` the
estimator is the mean of ``w_i I(g(x_i) <= 0)``, the effective sample size is
``(sum w)^2 / sum w^2`` and the largest normalised weight ``max w / sum w``.
For directional sampling with a constant entry radius ``r`` in two dimensions
the conditional failure probability is the chi-square tail ``exp(-r^2 / 2)``.
For the affine limit state ``g = a + b u`` with ``b != 0`` the reliability
index is ``a / |b|``. The other cases are refusals, checked by exception type
and a fragment of the message that names the reason.
"""

from __future__ import annotations

import math
import unittest

from uncertis.engineering.reliability.analysis import (
    DirectionalSamplingResult,
    DirectReliabilityResult,
    LimitState,
    LinearNormalFORMResult,
    WeightedFailureResult,
    estimate_directional_failure_probability,
    estimate_failure_probability,
    estimate_weighted_failure_probability,
    linear_normal_form,
)
from uncertis.uq.monte_carlo import estimate_mean, estimate_probability


def _first(vector: tuple[float, ...]) -> float:
    """Return the first coordinate, the limit state ``g(x) = x_0``."""
    return vector[0]


class LimitStateTests(unittest.TestCase):
    """Construction and evaluation checks of :class:`LimitState`."""

    def test_construction_refusals(self) -> None:
        """A non-callable, a non-string name, a blank name and dimension 0."""
        with self.assertRaisesRegex(TypeError, "callable"):
            LimitState(3.0, "g")  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "name must be a string"):
            LimitState(_first, 7)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "name must not be empty"):
            LimitState(_first, "   ")
        with self.assertRaisesRegex(ValueError, "dimension must be positive"):
            LimitState(_first, "g", dimension=0)

    def test_evaluation_refusals(self) -> None:
        """A set is no sequence, an empty vector has no value, a wrong length fails."""
        state = LimitState(_first, "g", dimension=2)
        with self.assertRaisesRegex(TypeError, "sequence"):
            state.evaluate({1.0, 2.0})  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "dimension does not match"):
            state.evaluate((1.0,))
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            LimitState(_first, "g").evaluate(())

    def test_failure_domain_is_closed(self) -> None:
        """``g = 0`` is failure; ``g > 0`` is not."""
        state = LimitState(_first, "g")
        self.assertTrue(state.failed((0.0,)))
        self.assertFalse(state.failed((1e-9,)))


class RecordValidationTests(unittest.TestCase):
    """The result records refuse inconsistent fields."""

    def test_direct_result_checks(self) -> None:
        """A wrong complement, a non-estimate and a bad label are refused."""
        failure = estimate_probability([True, False, False, False])
        self.assertEqual(failure.probability, 0.25)
        with self.assertRaisesRegex(TypeError, "ProbabilityEstimate"):
            DirectReliabilityResult(0.25, 0.75, "g")  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "complement failure"):
            DirectReliabilityResult(failure, 0.5, "g")
        with self.assertRaisesRegex(TypeError, "must be a string"):
            DirectReliabilityResult(failure, 0.75, 3)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            DirectReliabilityResult(failure, 0.75, " ")
        good = DirectReliabilityResult(failure, 0.75, "g")
        self.assertEqual(good.evaluations, 4)
        self.assertEqual(good.standard_error, failure.standard_error)

    def test_weighted_result_checks(self) -> None:
        """Count, effective sample size and largest weight are range checked."""
        mean = estimate_mean([0.0, 3.0])
        with self.assertRaisesRegex(TypeError, "MonteCarloEstimate"):
            WeightedFailureResult(1.5, 1, 1.6, 0.75)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "cannot exceed sample_size"):
            WeightedFailureResult(mean, 3, 1.6, 0.75)
        for ess in (0.5, 2.5):
            with self.subTest(ess=ess):
                with self.assertRaisesRegex(ValueError, "outside"):
                    WeightedFailureResult(mean, 1, ess, 0.75)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            WeightedFailureResult(mean, 1, 1.6, 0.0)

    def test_form_result_checks(self) -> None:
        """Vectors must be equal and non-empty; the normal must have norm one."""
        with self.assertRaisesRegex(ValueError, "equally sized"):
            LinearNormalFORMResult(1.0, 0.1, (), (), 0.0)
        with self.assertRaisesRegex(ValueError, "equally sized"):
            LinearNormalFORMResult(1.0, 0.1, (1.0, 2.0), (1.0,), 0.0)
        with self.assertRaisesRegex(ValueError, "norm one"):
            LinearNormalFORMResult(1.0, 0.1, (1.0, 2.0), (1.0, 1.0), 0.0)

    def test_directional_result_checks(self) -> None:
        """Dimension, direction count and finite count are consistent."""
        mean = estimate_mean([0.0, 0.5, 1.0])
        with self.assertRaisesRegex(TypeError, "MonteCarloEstimate"):
            DirectionalSamplingResult(0.5, 2, 3, 2)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "dimension must be positive"):
            DirectionalSamplingResult(mean, 0, 3, 2)
        with self.assertRaisesRegex(ValueError, "equal estimate sample_size"):
            DirectionalSamplingResult(mean, 2, 4, 2)
        with self.assertRaisesRegex(ValueError, "cannot exceed directions"):
            DirectionalSamplingResult(mean, 2, 3, 4)
        good = DirectionalSamplingResult(mean, 2, 3, 2)
        self.assertEqual(good.standard_error, mean.standard_error)
        self.assertEqual(good.evaluations, mean.evaluations)


class EstimatorTests(unittest.TestCase):
    """Estimator refusals and small hand-checked cases."""

    def test_direct_estimator_refusals(self) -> None:
        """Type of the limit state and an empty sample list."""
        with self.assertRaisesRegex(TypeError, "LimitState"):
            estimate_failure_probability(_first, [(0.0,)])  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "samples must not be empty"):
            estimate_failure_probability(LimitState(_first, "g"), [])

    def test_weighted_estimator_hand_case(self) -> None:
        """Weights 1 and 3, only the second sample fails.

        The estimate is ``(0 + 3) / 2 = 1.5``; the effective sample size is
        ``4^2 / (1 + 9) = 1.6`` and the largest normalised weight is ``0.75``.
        """
        result = estimate_weighted_failure_probability(
            LimitState(_first, "g"), [(1.0,), (-1.0,)], [1.0, 3.0]
        )
        self.assertEqual(result.estimate.estimate, 1.5)
        self.assertEqual(result.observed_failures, 1)
        self.assertAlmostEqual(result.weight_effective_sample_size, 1.6, delta=1e-15)
        self.assertEqual(result.max_normalized_weight, 0.75)

    def test_weighted_estimator_refusals(self) -> None:
        """Type, length mismatch, a single sample and all-zero weights."""
        state = LimitState(_first, "g")
        with self.assertRaisesRegex(TypeError, "LimitState"):
            estimate_weighted_failure_probability(
                _first,
                [(1.0,), (2.0,)],
                [1.0, 1.0],  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            estimate_weighted_failure_probability(state, [(1.0,), (2.0,)], [1.0])
        with self.assertRaisesRegex(ValueError, "at least two samples"):
            estimate_weighted_failure_probability(state, [(1.0,)], [1.0])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            estimate_weighted_failure_probability(state, [(1.0,), (-1.0,)], [0.0, 0.0])

    def test_linear_form_refusals(self) -> None:
        """No coefficients, or all zero, leaves no direction."""
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            linear_normal_form(1.0, [])
        with self.assertRaisesRegex(ValueError, "positive Euclidean norm"):
            linear_normal_form(1.0, [0.0, 0.0])

    def test_linear_form_closed_form(self) -> None:
        """``g = 5 + 3 u1 + 4 u2``: ``beta = 1``, design point ``(-0.6, -0.8)``."""
        result = linear_normal_form(5.0, [3.0, 4.0])
        self.assertAlmostEqual(result.reliability_index, 1.0, delta=1e-15)
        self.assertAlmostEqual(result.design_point[0], -0.6, delta=1e-15)
        self.assertAlmostEqual(result.design_point[1], -0.8, delta=1e-15)
        self.assertAlmostEqual(result.boundary_residual, 0.0, delta=1e-14)

    def test_directional_refusals(self) -> None:
        """Callable, dimension and direction count."""
        with self.assertRaisesRegex(TypeError, "callable"):
            estimate_directional_failure_probability(
                1.0,
                dimension=2,
                directions=4,  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "dimension must be positive"):
            estimate_directional_failure_probability(
                lambda d: None, dimension=0, directions=4
            )
        with self.assertRaisesRegex(ValueError, "at least two"):
            estimate_directional_failure_probability(
                lambda d: None, dimension=2, directions=1
            )

    def test_directional_constant_radius(self) -> None:
        """With radius 1 in two dimensions every direction contributes ``exp(-1/2)``.

        The chi-square tail with two degrees of freedom is ``exp(-r^2 / 2)``;
        the regularised gamma routine agrees to 1e-12 relative.
        """
        result = estimate_directional_failure_probability(
            lambda d: 1.0, dimension=2, directions=5, seed=1
        )
        self.assertEqual(result.finite_boundaries, 5)
        self.assertAlmostEqual(
            result.failure_probability / math.exp(-0.5), 1.0, delta=1e-12
        )
        self.assertEqual(result.standard_error, result.estimate.standard_error)

    def test_directional_none_means_no_failure(self) -> None:
        """No boundary on any ray gives probability 0 and no finite boundary."""
        result = estimate_directional_failure_probability(
            lambda d: None, dimension=3, directions=4, seed=2
        )
        self.assertEqual(result.failure_probability, 0.0)
        self.assertEqual(result.finite_boundaries, 0)

    def test_directional_bad_radius(self) -> None:
        """A negative or infinite radius is refused and names the direction."""
        for radius in (-1.0, math.inf):
            with self.subTest(radius=radius):
                with self.assertRaisesRegex(ValueError, r"direction 0"):
                    estimate_directional_failure_probability(
                        lambda d, r=radius: r, dimension=2, directions=3, seed=3
                    )


if __name__ == "__main__":
    unittest.main()
