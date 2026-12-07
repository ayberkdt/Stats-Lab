"""Guard branches of the variance-reduction estimators.

The estimator inputs are constants or short fixed lists, so the expected values
are exact: a constant integrand has zero stratum variances and a degenerate
interval at its value; ``allocate_stratified_budget`` with a total equal to the
minimum times the stratum count must return the minimum everywhere. The result
records are rebuilt with ``dataclasses.replace`` so that every invariant of
``__post_init__`` is exercised on an otherwise genuine result.

References:
    [REF-OWEN-2013, Chapters 2, 8 and 9] for the estimators and the
    efficiency score ``standard_error**2 * evaluations``.

"""

from __future__ import annotations

import dataclasses
import math
import unittest
from types import SimpleNamespace

from uncertis.uq.monte_carlo import (
    EfficiencyComparison,
    ImportanceSamplingResult,
    StratifiedEstimate,
    allocate_stratified_budget,
    compare_efficiency,
    estimate_antithetic_uniform,
    estimate_control_variate,
    estimate_importance_sampling,
    estimate_stratified_uniform,
)
from uncertis.uq.monte_carlo.variance_reduction import ControlVariateResult


def constant(u: float) -> float:
    """Return the constant 3 whatever the argument."""
    return 3.0


def uniform_density(x: float) -> float:
    """Return the density of ``Uniform(0, 1)``."""
    return 1.0 if 0.0 <= x <= 1.0 else 0.0


def zero_density(x: float) -> float:
    """Return a density that vanishes everywhere."""
    return 0.0


def unit_sampler(generator: object) -> float:
    """Draw a uniform variate from the supplied generator."""
    return generator.random()  # type: ignore[attr-defined]


def identity(x: float) -> float:
    """Return the argument."""
    return x


class StratifiedTests(unittest.TestCase):
    """Stratified estimation of a constant and invariant checks."""

    def setUp(self) -> None:
        """Build a genuine result for two strata."""
        self.result = estimate_stratified_uniform(constant, [2, 3], seed=1)

    def test_constant_integrand_has_a_degenerate_interval(self) -> None:
        """Every stratum variance is zero, so the interval is the single point 3.

        The weight is exactly 1/2 for two strata, so the estimate
        ``0.5 * (3 + 3)`` is exactly 3.

        """
        self.assertEqual(self.result.estimate, 3.0)
        self.assertEqual(self.result.standard_error, 0.0)
        interval = self.result.confidence_interval
        self.assertEqual((interval.lower, interval.upper), (3.0, 3.0))
        self.assertEqual(self.result.evaluations, 5)

    def test_invalid_designs_are_refused(self) -> None:
        """A non-callable, a non-sequence and an empty or short allocation."""
        with self.assertRaisesRegex(TypeError, "function must be callable"):
            estimate_stratified_uniform(3.0, [2, 2])  # type: ignore[arg-type]
        with self.assertRaisesRegex(TypeError, "allocations must be a sequence"):
            estimate_stratified_uniform(constant, 4)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            estimate_stratified_uniform(constant, [])
        with self.assertRaisesRegex(ValueError, "at least two"):
            estimate_stratified_uniform(constant, [2, 1])

    def test_result_invariants_are_enforced_on_rebuild(self) -> None:
        """Each altered field of the genuine result is refused with its reason."""
        cases = (
            ({"confidence_interval": (3.0, 3.0)}, TypeError, "ConfidenceInterval"),
            (
                {"allocations": (), "stratum_means": (), "stratum_variances": ()},
                ValueError,
                "must not be empty",
            ),
            ({"stratum_means": (3.0,)}, ValueError, "must align"),
            ({"allocations": (1, 4), "evaluations": 5}, ValueError, "at least two"),
            ({"evaluations": 6}, ValueError, "allocation total"),
            ({"estimator_variance": 1.0}, ValueError, "square to estimator_variance"),
        )
        for change, error, fragment in cases:
            with self.subTest(change=change):
                with self.assertRaisesRegex(error, fragment):
                    dataclasses.replace(self.result, **change)
        self.assertIsInstance(self.result, StratifiedEstimate)


class OtherEstimatorTests(unittest.TestCase):
    """Antithetic, control-variate and importance-sampling refusals."""

    def test_antithetic_needs_a_callable_and_two_pairs(self) -> None:
        """A non-callable and a single pair are refused."""
        with self.assertRaisesRegex(TypeError, "function must be callable"):
            estimate_antithetic_uniform(1.0, pairs=10)  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "pairs must be at least two"):
            estimate_antithetic_uniform(identity, pairs=1)

    def test_control_variate_refusals(self) -> None:
        """Too few pairs and a control without variation."""
        with self.assertRaisesRegex(ValueError, "at least two pairs"):
            estimate_control_variate([1.0], [1.0], known_control_mean=0.0)
        with self.assertRaisesRegex(ValueError, "requires control variation"):
            estimate_control_variate(
                [1.0, 2.0, 3.0], [5.0, 5.0, 5.0], known_control_mean=5.0
            )

    def test_control_variate_result_needs_a_monte_carlo_estimate(self) -> None:
        """The nested estimate must be the library's estimate type."""
        with self.assertRaisesRegex(TypeError, "MonteCarloEstimate"):
            ControlVariateResult(1.0, 0.5, 1.0, 1.0)  # type: ignore[arg-type]

    def test_importance_sampling_refusals(self) -> None:
        """Non-callables, a short sample and densities that vanish everywhere."""
        with self.assertRaisesRegex(TypeError, "target_density must be callable"):
            estimate_importance_sampling(
                identity, 1.0, uniform_density, unit_sampler, sample_size=10
            )  # type: ignore[arg-type]
        with self.assertRaisesRegex(ValueError, "sample_size must be at least two"):
            estimate_importance_sampling(
                identity, uniform_density, uniform_density, unit_sampler, sample_size=1
            )
        with self.assertRaisesRegex(ValueError, "at least one importance weight"):
            estimate_importance_sampling(
                identity,
                zero_density,
                uniform_density,
                unit_sampler,
                sample_size=5,
                seed=1,
            )

    def test_importance_result_invariants_are_enforced_on_rebuild(self) -> None:
        """Equal target and proposal give unit weights; invalid diagnostics are refused.

        With target equal to proposal every weight is 1, so the effective
        sample size is the sample size 8 and the largest normalized weight is
        1/8.

        """
        result = estimate_importance_sampling(
            identity,
            uniform_density,
            uniform_density,
            unit_sampler,
            sample_size=8,
            seed=2,
        )
        self.assertAlmostEqual(result.effective_sample_size, 8.0, delta=1e-12)
        self.assertAlmostEqual(result.max_normalized_weight, 0.125, delta=1e-15)
        with self.assertRaisesRegex(TypeError, "MonteCarloEstimate"):
            dataclasses.replace(result, estimate=1.0)
        with self.assertRaisesRegex(ValueError, r"lie in \[1, sample_size\]"):
            dataclasses.replace(result, effective_sample_size=0.5)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            dataclasses.replace(result, max_normalized_weight=0.0)
        self.assertIsInstance(result, ImportanceSamplingResult)


class AllocationTests(unittest.TestCase):
    """Neyman allocation edge cases."""

    def test_total_equal_to_the_minimum_gives_the_minimum_everywhere(self) -> None:
        """Three strata at minimum 4 and total 12 leave nothing to distribute."""
        self.assertEqual(
            allocate_stratified_budget([1.0, 2.0, 3.0], 12, minimum_per_stratum=4),
            (4, 4, 4),
        )

    def test_refusals(self) -> None:
        """No strata and a minimum below two."""
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            allocate_stratified_budget([], 10)
        with self.assertRaisesRegex(ValueError, "at least two"):
            allocate_stratified_budget([1.0, 1.0], 10, minimum_per_stratum=1)


class EfficiencyTests(unittest.TestCase):
    """Cost-normalised comparison."""

    def test_labels_and_gain_are_validated(self) -> None:
        """Labels must be non-empty text and the gain a non-negative number."""
        base = {
            "baseline_label": "a",
            "candidate_label": "b",
            "baseline_variance_cost": 1.0,
            "candidate_variance_cost": 1.0,
            "efficiency_gain": 1.0,
        }
        for change, error, fragment in (
            ({"baseline_label": 3}, TypeError, "baseline_label must be a string"),
            ({"candidate_label": " "}, ValueError, "candidate_label must not be empty"),
            ({"efficiency_gain": "high"}, TypeError, "efficiency_gain must be a real"),
            ({"efficiency_gain": -1.0}, ValueError, "non-negative"),
            ({"efficiency_gain": math.nan}, ValueError, "not NaN"),
        ):
            with self.subTest(change=change):
                with self.assertRaisesRegex(error, fragment):
                    EfficiencyComparison(**{**base, **change})

    def test_zero_evaluations_and_double_zero_scores_are_refused(self) -> None:
        """A score needs positive work and at least one non-zero error."""
        ok = SimpleNamespace(standard_error=0.1, evaluations=10)
        with self.assertRaisesRegex(ValueError, "evaluations must be positive"):
            compare_efficiency(ok, SimpleNamespace(standard_error=0.1, evaluations=0))
        exact = SimpleNamespace(standard_error=0.0, evaluations=10)
        with self.assertRaisesRegex(ValueError, "both scores are zero"):
            compare_efficiency(exact, exact)

    def test_exact_candidate_has_infinite_gain(self) -> None:
        """Baseline score ``0.1^2 * 10 = 0.1``; a zero-error candidate beats it."""
        gain = compare_efficiency(
            SimpleNamespace(standard_error=0.1, evaluations=10),
            SimpleNamespace(standard_error=0.0, evaluations=10),
        )
        self.assertEqual(gain.efficiency_gain, math.inf)
        self.assertAlmostEqual(gain.baseline_variance_cost, 0.1, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
