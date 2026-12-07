"""Guard branches of the stochastic optimizers must refuse or flag, not guess.

Covers ``adam``, ``sgd`` and ``sample_average`` of
``uncertis.numerics.optimize.stochastic``. Expected values come from closed
forms:

* the sample-average loss ``(x - xi)^2`` with gradient ``2 (x - xi)``, whose
  mean at ``x = 0`` over the scenarios ``1, 3`` is ``(1 + 9) / 2 = 5`` and
  whose mean gradient is ``(-2 - 6) / 2 = -4``;
* a penalty of 100 for one failed scenario of three, giving the mean
  ``(1 + 100 + 9) / 3``;
* the gradient mapping ``(x - P(x - t g)) / t`` of a box, evaluated by hand.

References:
    [EQ-OPT-SAA-001], [EQ-OPT-SGD-002], [EQ-OPT-ADAM-002].

"""

from __future__ import annotations

import math
import unittest

from uncertis.numerics.optimize import (
    adam_minimize,
    box_gradient_mapping,
    sgd_minimize,
)
from uncertis.numerics.optimize.stochastic.sample_average import (
    SampleAverageObjective,
    SampleFailureError,
    Scenario,
    ScenarioProvider,
    ScenarioSet,
    finite_sum_objective,
    replicated_saa,
    solve_saa,
    streaming_objective,
)


def _loss(x: tuple[float, ...], xi: float) -> float:
    """Return ``(x - xi)^2``, failing with ``ValueError`` for ``xi < 0``.

    References:
        [EQ-OPT-SAA-001]. Closed form.

    """
    if xi < 0.0:
        raise ValueError("negative realization")
    return (x[0] - xi) ** 2


def _gradient(x: tuple[float, ...], xi: float) -> tuple[float, ...]:
    """Return ``2 (x - xi)``, the gradient of :func:`_loss`.

    References:
        [EQ-OPT-SAA-001]. Closed form.

    """
    return (2.0 * (x[0] - xi),)


def _quadratic(x: tuple[float, ...], stream: object) -> tuple[float, tuple[float, ...]]:
    """Return the loss ``x^2`` and gradient ``2 x`` of a noise-free objective.

    References:
        [EQ-OPT-ADAM-002]. Closed form.

    """
    return x[0] ** 2, (2.0 * x[0],)


class AdamAndSgdGuardTests(unittest.TestCase):
    """Window and argument checks of the first-order stochastic methods."""

    def test_adam_iterations_must_be_an_integer(self) -> None:
        """A float iteration count is refused, not truncated."""
        with self.assertRaisesRegex(ValueError, "iterations must be a positive"):
            adam_minimize(_quadratic, [1.0], iterations=10.0)  # type: ignore[arg-type]

    def test_adam_smoothed_loss_window(self) -> None:
        """The smoothing window must be a positive integer.

        Control: with ``f = x^2`` the trailing mean of the last two losses of
        the recorded trace is their mean, computed here from the trace.

        """
        result = adam_minimize(_quadratic, [1.0], iterations=5)
        for window in (0, -1, True, 2.5):
            with self.subTest(window=window):
                with self.assertRaisesRegex(ValueError, "window must be a positive"):
                    result.smoothed_loss(window)  # type: ignore[arg-type]
        expected = (result.losses[-2] + result.losses[-1]) / 2.0
        self.assertAlmostEqual(result.smoothed_loss(2), expected, delta=1e-15)

    def test_sgd_without_a_recorded_loss(self) -> None:
        """A run stopped at its first call has no loss to average.

        The objective returns a NaN loss at iteration 1 and ``on_nonfinite``
        is ``"stop"``, so the trace is empty; the smoothed loss must say so
        instead of dividing by zero. The iterate stays at the start.

        """
        result = sgd_minimize(
            lambda x, stream: (math.nan, (1.0,)), [0.0], on_nonfinite="stop"
        )
        self.assertEqual(result.status, "nonfinite")
        self.assertFalse(result.converged)
        self.assertEqual(result.losses, ())
        self.assertEqual(result.x, (0.0,))
        with self.assertRaisesRegex(ValueError, "no loss was recorded"):
            result.smoothed_loss()

    def test_gradient_mapping_refusals(self) -> None:
        """A bad step or a gradient of the wrong length is refused."""
        for step in (0.0, -1.0, math.inf, math.nan):
            with self.subTest(step=step):
                with self.assertRaisesRegex(ValueError, "step must be positive"):
                    box_gradient_mapping([0.5], [1.0], 0.0, 1.0, step=step)
        with self.assertRaisesRegex(ValueError, "gradient length"):
            box_gradient_mapping([0.5], [1.0, 2.0], 0.0, 1.0)

    def test_gradient_mapping_value(self) -> None:
        """Control: ``G_1(0.5) = 0.5`` for ``g = 1`` on ``[0, 1]``.

        ``P(0.5 - 1) = P(-0.5) = 0``, so ``G = (0.5 - 0) / 1 = 0.5``.

        """
        self.assertEqual(box_gradient_mapping([0.5], [1.0], 0.0, 1.0), (0.5,))


class ScenarioGuardTests(unittest.TestCase):
    """Scenario batches refuse malformed identifiers, weights and replicates."""

    def test_identifiers_must_be_non_negative_integers(self) -> None:
        """A negative or boolean identifier is refused."""
        for identifier in (-1, True):
            with self.subTest(identifier=identifier):
                with self.assertRaisesRegex(ValueError, "non-negative integers"):
                    ScenarioSet(
                        (Scenario(identifier, None, 1.0),),
                        None,
                        "user",
                        0,
                        None,
                        "user",
                    )

    def test_weights_must_be_positive_and_finite(self) -> None:
        """Zero, negative and infinite weights are refused."""
        for weight in (0.0, -1.0, math.inf):
            with self.subTest(weight=weight):
                with self.assertRaisesRegex(ValueError, "positive and finite"):
                    ScenarioSet.from_values([1.0, 2.0], weights=[1.0, weight])

    def test_replicate_must_be_an_integer(self) -> None:
        """A float replicate number is refused by the provider."""
        provider = ScenarioProvider(lambda stream: 1.0, 1)
        for replicate in (1.5, True):
            with self.subTest(replicate=replicate):
                with self.assertRaisesRegex(ValueError, "replicate must be"):
                    provider.draw(3, replicate=replicate)  # type: ignore[arg-type]


class SampleAverageGuardTests(unittest.TestCase):
    """Failure policies of the fixed-sample objective at their edges."""

    def test_penalty_policy_counts_the_failed_scenario(self) -> None:
        """A failed scenario costs the penalty and is counted by identifier.

        Scenarios ``1, -1, 3`` at ``x = 0``: the second raises, so the mean is
        ``(1 + 100 + 9) / 3`` and the failure counts are ``{1: 1}``.

        """
        objective = SampleAverageObjective(
            ScenarioSet.from_values([1.0, -1.0, 3.0]),
            _loss,
            _gradient,
            failure="penalty",
            penalty=100.0,
        )
        self.assertAlmostEqual(objective.value((0.0,)), 110.0 / 3.0, delta=1e-12)
        self.assertEqual(objective.failure_counts(), {1: 1})

    def test_exclude_policy_on_a_mini_batch(self) -> None:
        """Excluded scenarios drop out of the mini-batch mean.

        Positions ``0, 1, 2`` hold ``1, -1, 3``; the middle one is excluded,
        leaving the mean loss 5 and mean gradient -4 derived in the module
        docstring. A batch holding only the failed scenario has nothing to
        average and is refused.

        """
        objective = SampleAverageObjective(
            ScenarioSet.from_values([1.0, -1.0, 3.0]),
            _loss,
            _gradient,
            failure="exclude",
        )
        value, gradient = objective.batch_value_and_gradient((0.0,), [0, 1, 2])
        self.assertAlmostEqual(value, 5.0, delta=1e-12)
        self.assertAlmostEqual(gradient[0], -4.0, delta=1e-12)
        with self.assertRaisesRegex(SampleFailureError, "every scenario failed"):
            objective.batch_value_and_gradient((0.0,), [1])

    def test_batch_indices_must_lie_inside_the_batch(self) -> None:
        """Empty, negative and too large positions are refused."""
        objective = SampleAverageObjective(
            ScenarioSet.from_values([1.0, 3.0]), _loss, _gradient
        )
        for indices in ([], [-1], [2]):
            with self.subTest(indices=indices):
                with self.assertRaisesRegex(ValueError, "positions inside the batch"):
                    objective.batch_value_and_gradient((0.0,), indices)

    def test_losses_with_every_scenario_excluded(self) -> None:
        """No usable scenario leaves no loss to return."""
        objective = SampleAverageObjective(
            ScenarioSet.from_values([-1.0, -2.0]), _loss, _gradient, failure="exclude"
        )
        with self.assertRaisesRegex(SampleFailureError, "every scenario failed"):
            objective.losses((0.0,))

    def test_moments_need_a_value_pass(self) -> None:
        """Moments of the last pass do not exist before any pass."""
        objective = SampleAverageObjective(
            ScenarioSet.from_values([1.0, 3.0]), _loss, _gradient
        )
        with self.assertRaisesRegex(ValueError, "no value pass"):
            objective.last_loss_moments()

    def test_batch_size_must_be_an_integer(self) -> None:
        """Both mini-batch factories refuse a non-integer batch size."""
        objective = SampleAverageObjective(
            ScenarioSet.from_values([1.0, 3.0]), _loss, _gradient
        )
        for batch_size in (1.5, True):
            with self.subTest(batch_size=batch_size):
                with self.assertRaisesRegex(ValueError, "batch_size must be"):
                    finite_sum_objective(objective, batch_size=batch_size)  # type: ignore[arg-type]
                with self.assertRaisesRegex(ValueError, "batch_size must be"):
                    streaming_objective(
                        lambda stream: 1.0,
                        _loss,
                        _gradient,
                        batch_size=batch_size,  # type: ignore[arg-type]
                    )

    def test_replicate_count_must_be_an_integer(self) -> None:
        """A float replicate count is refused before any batch is drawn."""
        with self.assertRaisesRegex(ValueError, "n_replicates must be a positive"):
            replicated_saa(
                _loss,
                ScenarioProvider(lambda stream: 1.0, 1),
                [0.0],
                n_scenarios=3,
                n_replicates=1.5,  # type: ignore[arg-type]
                n_holdout=3,
            )

    def test_unminimisable_batch_is_reported_as_stagnation(self) -> None:
        """A sample average without a minimiser is not reported as solved.

        The loss ``-x`` for ``x <= 1`` and ``10`` beyond (the same for every
        scenario) has no minimiser; the solver stops on the jump with a
        non-zero gradient and the status must say ``"stagnation"`` with
        ``converged=False``, at the last good point ``x = 1`` with value
        ``-1``.

        """

        def ramp(x: tuple[float, ...], xi: float) -> float:
            """Return ``-x`` for ``x <= 1`` and ``10`` beyond."""
            return -x[0] if x[0] <= 1.0 else 10.0

        result = solve_saa(
            ramp,
            ScenarioSet.from_values([0.0, 0.0]),
            [0.0],
            gradient=lambda x, xi: (-1.0,),
        )
        self.assertFalse(result.converged)
        self.assertEqual(result.status, "stagnation")
        self.assertEqual(result.x, (1.0,))
        self.assertEqual(result.value, -1.0)


if __name__ == "__main__":
    unittest.main()
