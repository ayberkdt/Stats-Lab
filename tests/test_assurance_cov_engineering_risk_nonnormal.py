"""Refusals and degenerate exits of the non-normal conformity routines.

The expected values are closed forms. A normal interval probability is
``Phi(b) - Phi(a)``; for ``N(0, 1)`` on ``[-1, 1]`` it is ``erf(1 / sqrt(2))``.
A reading with infinite noise teaches nothing, so the loss after it equals
the loss now. When the other components already make acceptance impossible
(the product of their conformance probabilities is below the acceptance
threshold) no outcome of a second reading can change the decision, so the
value of reading is zero before its cost. The remaining cases are refusals,
checked by exception type and a fragment of the message that names the
reason.
"""

from __future__ import annotations

import math
import unittest
from statistics import NormalDist

from uncertis.engineering.risk.conformity.nonnormal import (
    GaussianItems,
    MeasurementErrorLaw,
    VectorSpec,
    all_conform_probability,
    equicorrelated_all_conform_probability,
    scale_mixture_error,
    sequential_conformity_plan,
    simulate_all_conform_probability,
    specific_risks_nonnormal,
    student_t_error,
    uniform_error,
    vector_best_retest,
    vector_decision,
    vector_retest_gain,
    vector_retest_value,
)
from uncertis.engineering.risk.conformity.two_sided import TwoSidedSpec

_STANDARD = NormalDist()


class ErrorLawTests(unittest.TestCase):
    """Field checks of :class:`MeasurementErrorLaw`."""

    def test_unknown_kind(self) -> None:
        """Only the four named kinds exist."""
        with self.assertRaisesRegex(ValueError, "kind must be one of"):
            MeasurementErrorLaw("laplace", 1.0)

    def test_student_t_needs_degrees_of_freedom(self) -> None:
        """A t law without ``dof`` is refused; with ``dof <= 2`` it has no variance."""
        with self.assertRaisesRegex(ValueError, "needs dof"):
            MeasurementErrorLaw("student_t", 1.0)
        with self.assertRaisesRegex(ValueError, "exceed 2"):
            student_t_error(1.0, 2.0)

    def test_mixture_weights_and_scales_positive(self) -> None:
        """A zero weight or a zero relative sd is refused by name."""
        with self.assertRaisesRegex(ValueError, "must be positive"):
            scale_mixture_error(1.0, [0.0, 1.0], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "must be positive"):
            scale_mixture_error(1.0, [0.5, 0.5], [1.0, 0.0])

    def test_unreachable_reading_has_zero_density(self) -> None:
        """A uniform error cannot reach a reading 1e4 prior sds away.

        The prior density at 1e4 standard deviations is ``exp(-5e7)``, which
        underflows to 0 in double precision, so the posterior is undefined
        and the routine refuses rather than dividing 0 by 0.
        """
        with self.assertRaisesRegex(ValueError, "zero density"):
            specific_risks_nonnormal(
                1e4, 0.0, 1.0, uniform_error(1.0), lower=-1.0, upper=1.0
            )


class ItemsRefusalTests(unittest.TestCase):
    """The Gaussian items record and the all-conform probabilities."""

    def test_covariance_shape_and_symmetry(self) -> None:
        """A ragged, asymmetric or wrongly sized covariance is refused."""
        with self.assertRaisesRegex(ValueError, "square"):
            GaussianItems((0.0, 0.0), ((1.0, 0.0), (0.0,)))
        with self.assertRaisesRegex(ValueError, "symmetric"):
            GaussianItems((0.0, 0.0), ((1.0, 0.5), (0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "sizes must match"):
            GaussianItems((0.0, 0.0), ((1.0,),))

    def test_equicorrelated_input_checks(self) -> None:
        """Size mismatch, non-positive sd, reversed limits and a short limit list."""
        with self.assertRaisesRegex(ValueError, "same positive length"):
            equicorrelated_all_conform_probability(
                [0.0, 0.0], [1.0], 0.5, lower=-1.0, upper=1.0
            )
        with self.assertRaisesRegex(ValueError, "must be positive"):
            equicorrelated_all_conform_probability(
                [0.0, 0.0], [1.0, 0.0], 0.5, lower=-1.0, upper=1.0
            )
        with self.assertRaisesRegex(ValueError, "below its upper"):
            equicorrelated_all_conform_probability(
                [0.0, 0.0], [1.0, 1.0], 0.5, lower=1.0, upper=-1.0
            )
        with self.assertRaisesRegex(ValueError, "one value per item"):
            equicorrelated_all_conform_probability(
                [0.0, 0.0], [1.0, 1.0], 0.5, lower=[-1.0], upper=1.0
            )

    def test_simulation_input_checks(self) -> None:
        """No limit, reversed limits and a covariance of the wrong size."""
        with self.assertRaisesRegex(ValueError, "at least one tolerance limit"):
            simulate_all_conform_probability([0.0], [[1.0]])
        with self.assertRaisesRegex(ValueError, "below its upper"):
            simulate_all_conform_probability([0.0], [[1.0]], lower=1.0, upper=-1.0)
        identity3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        with self.assertRaisesRegex(ValueError, "sizes must match"):
            simulate_all_conform_probability(
                [0.0, 0.0], identity3, lower=-1.0, upper=1.0
            )

    def test_all_conform_input_checks(self) -> None:
        """No limit and reversed limits are refused before any integration."""
        items = GaussianItems((0.0, 0.0), ((1.0, 0.0), (0.0, 1.0)))
        with self.assertRaisesRegex(ValueError, "at least one tolerance limit"):
            all_conform_probability(items)
        with self.assertRaisesRegex(ValueError, "below its upper"):
            all_conform_probability(items, lower=1.0, upper=-1.0)

    def test_single_item_is_its_marginal(self) -> None:
        """One item: the probability is ``Phi(1) - Phi(-1) = erf(1/sqrt 2)``."""
        items = GaussianItems((0.0,), ((1.0,),))
        result = all_conform_probability(items, lower=-1.0, upper=1.0)
        expected = math.erf(1.0 / math.sqrt(2.0))
        self.assertEqual(result.method, "quadrature")
        self.assertEqual(result.standard_error, 0.0)
        self.assertAlmostEqual(result.probability, expected, delta=1e-14)
        self.assertEqual(result.independent_product, result.marginals[0])


class VectorSpecAndDecisionTests(unittest.TestCase):
    """Specification and input checks of the vector decisions."""

    SPEC = VectorSpec((0.0, 0.0), (2.0, 2.0), 1.0, 1.0, 0.0)

    def test_spec_checks(self) -> None:
        """Unequal limit lengths and a negative reading cost are refused."""
        with self.assertRaisesRegex(ValueError, "same positive length"):
            VectorSpec((0.0,), (1.0, 2.0), 1.0, 1.0)
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            VectorSpec((0.0,), (1.0,), 1.0, 1.0, retest_cost=-0.1)

    def test_decision_needs_positive_sds(self) -> None:
        """A zero posterior sd is refused by name."""
        with self.assertRaisesRegex(ValueError, "must be positive"):
            vector_decision([1.0, 1.0], [1.0, 0.0], self.SPEC)

    def test_retest_noise_checks(self) -> None:
        """Both the best-retest and the gain function check the noise list."""
        with self.assertRaisesRegex(ValueError, "retest_noise_sds must be positive"):
            vector_best_retest([1.0, 1.0], [1.0, 1.0], [1.0, 0.0], self.SPEC)
        with self.assertRaisesRegex(ValueError, "retest_noise_sds must be positive"):
            vector_retest_gain([1.0, 1.0], [1.0, 1.0], [1.0], self.SPEC, [0])

    def test_three_components_cannot_be_read_together(self) -> None:
        """A subset of three is refused: only one or two can be read again."""
        spec = VectorSpec((0.0,) * 3, (2.0,) * 3, 1.0, 1.0, 0.0)
        with self.assertRaisesRegex(ValueError, "at most two components"):
            vector_retest_gain([1.0] * 3, [1.0] * 3, [1.0] * 3, spec, [0, 1, 2])

    def test_value_input_checks(self) -> None:
        """Length, positivity and order/cap checks of the value routine."""
        spec = self.SPEC
        good = ([1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0])
        with self.assertRaisesRegex(ValueError, "one value per component"):
            vector_retest_value([1.0], good[1], good[2], good[3], spec)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            vector_retest_value(good[0], good[1], [1.0, 0.0], good[3], spec)
        with self.assertRaisesRegex(ValueError, "order must be at least 4"):
            vector_retest_value(*good, spec, order=3)
        with self.assertRaisesRegex(ValueError, "max_components 1 or 2"):
            vector_retest_value(*good, spec, max_components=3)

    def test_plan_input_checks(self) -> None:
        """The sequential plan checks its positivity and size arguments."""
        spec = TwoSidedSpec(0.0, 2.0, 1.0, 1.0, 0.0)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            sequential_conformity_plan(1.0, 0.0, 1.0, spec, 2)
        with self.assertRaisesRegex(ValueError, "at least 1"):
            sequential_conformity_plan(1.0, 1.0, 1.0, spec, 0)
        with self.assertRaisesRegex(ValueError, "grid_points 51"):
            sequential_conformity_plan(1.0, 1.0, 1.0, spec, 2, grid_points=50)


class RetestValueEdgeTests(unittest.TestCase):
    """Cases where a second reading cannot change the decision."""

    def test_reading_without_information_has_no_value(self) -> None:
        """Noise 1e150 leaves the posterior sd unchanged (``r = 1e300``).

        The posterior sd after the reading is ``sqrt(1 * 1e300 / (1 + 1e300))
        = 1``, so the second reading carries no information: the loss after
        it equals the loss now and the gain is zero, for one component and
        for the pair; ties keep the decision without a retest.
        """
        spec = VectorSpec((0.0, 0.0), (2.0, 2.0), 1.0, 1.0, 0.0)
        for cap in (1, 2):
            with self.subTest(max_components=cap):
                choice = vector_best_retest(
                    [1.0, 1.9], [1.0, 1.0], [1e150, 1e150], spec, max_components=cap
                )
                self.assertEqual(choice.components, ())
                self.assertEqual(choice.gain, 0.0)
        for subset in ([0], [1], [0, 1]):
            with self.subTest(subset=subset):
                gain = vector_retest_gain(
                    [1.0, 1.9], [1.0, 1.0], [1e150, 1e150], spec, subset
                )
                self.assertAlmostEqual(gain, 0.0, delta=1e-12)

    def test_acceptance_set_of_measure_zero(self) -> None:
        """When the threshold equals the best conformance level, reading is worthless.

        One component on ``[-1, 1]``, ``sd = noise = 1`` so the posterior sd
        after the reading is ``sqrt(1/2)``. With ``c_A = p`` and ``c_R = 1 -
        p`` for ``p`` the centre conformance at that sd the threshold is
        ``p``: the vector is accepted only when the new mean is exactly at
        the centre, an event of probability zero. The expected loss after
        the reading is then ``c_R P_now``, which is also the loss now (the
        reject branch is the cheaper one), so the gain is zero.
        """
        sd_after = math.sqrt(1.0 * 1.0 * 1.0 / (1.0 + 1.0))
        p = _STANDARD.cdf((1.0 - 0.0) / sd_after) - _STANDARD.cdf(
            (-1.0 - 0.0) / sd_after
        )
        self.assertGreater(p, 0.5)
        spec = VectorSpec((-1.0,), (1.0,), p, 1.0 - p, 0.0)
        self.assertEqual(spec.threshold, p)
        gain = vector_retest_gain([0.0], [1.0], [1.0], spec, [0])
        now = vector_decision([0.0], [1.0], spec).expected_loss
        self.assertEqual(vector_decision([0.0], [1.0], spec).action, "reject")
        self.assertGreater(now, 0.0)
        self.assertAlmostEqual(gain, 0.0, delta=1e-12)

    def test_hopeless_other_components_make_reading_worthless(self) -> None:
        """Another component at 3 sd above its range pins the decision to reject.

        The third component has conformance ``Phi(-1) - Phi(-3) = 0.157``,
        below the threshold ``0.5``; every outcome of reading components 0
        and 1 leaves ``P(all) <= 0.157 < 0.5``, so the vector is rejected
        whatever is read and the expected loss after equals the loss now.
        The pair is integrated by an order-40 Gauss-Legendre rule; the
        integrand is smooth (a normal density times an interval
        probability); the rule's error is far below 1e-12 there, while the
        default order 16 leaves about 4e-9.
        """
        spec = VectorSpec((0.0,) * 3, (2.0,) * 3, 1.0, 1.0, 0.0)
        gain = vector_retest_gain(
            [1.0, 1.0, 3.0],
            [1.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            spec,
            [0, 1],
            inner_order=40,
        )
        self.assertAlmostEqual(gain, 0.0, delta=1e-12)

    def test_certain_nonconformity_costs_only_the_readings(self) -> None:
        """A third component 98 sd out has conformance exactly 0.

        Then both ``P(all)`` now and after any reading are 0, no decision can
        gain, and the gain of reading two components at 0.1 each is ``-0.2``.
        """
        spec = VectorSpec((0.0,) * 3, (2.0,) * 3, 1.0, 1.0, 0.1)
        gain = vector_retest_gain([1.0, 1.0, 100.0], [1.0] * 3, [1.0] * 3, spec, [0, 1])
        self.assertAlmostEqual(gain, -0.2, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
