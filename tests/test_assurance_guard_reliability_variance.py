"""The reliability variance of weighted running moments must not cancel.

The expected values are exact rational arithmetic with ``fractions.Fraction``
on the floats as given. For weights ``w_i`` and values ``x_i`` the weighted
mean is ``m = sum w x / W``, ``S = sum w (x - m)^2`` and the reliability
variance is ``S / (W - V / W)`` with ``V = sum w^2``. The denominator equals
``2 sum_{i<j} w_i w_j / W`` (because ``W^2 - V = 2 sum_{i<j} w_i w_j``), a sum
of positive terms, so it is positive whenever two observations carry weight.
The reproducers have closed forms:

* values 1 and 2 with weights 1 and ``e``: ``S = e / (1 + e)``, the
  denominator is ``2 e / (1 + e)``, the variance is exactly ``1/2``;
* values 1, 2, 3 with weights ``1e18``, 1, 1: the variance is ``5/4``.

References:
    [REF-WEST-1979]. The closed forms above are derived in this docstring.

"""

from __future__ import annotations

import json
import math
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.streaming import WeightedRunningMoments

RELATIVE = 1e-11


def exact_reliability(values: list[float], weights: list[float]) -> Fraction:
    """Return the reliability variance of the pairs in exact arithmetic.

    References:
        [REF-WEST-1979]. The formula in the module docstring.

    """
    xs = [Fraction(v) for v in values]
    ws = [Fraction(w) for w in weights]
    total = sum(ws, Fraction(0))
    mean = sum((w * x for w, x in zip(ws, xs, strict=True)), Fraction(0)) / total
    s = sum((w * (x - mean) ** 2 for w, x in zip(ws, xs, strict=True)), Fraction(0))
    squares = sum((w * w for w in ws), Fraction(0))
    return s / (total - squares / total)


def accumulate(values: list[float], weights: list[float]) -> WeightedRunningMoments:
    """Return an accumulator holding the pairs.

    References:
        [REF-WEST-1979]. No equation is evaluated.

    """
    moments = WeightedRunningMoments()
    for value, weight in zip(values, weights, strict=True):
        moments.push(value, weight)
    return moments


class ReliabilityVarianceTest(unittest.TestCase):
    """The reliability variance agrees with exact arithmetic."""

    def assert_matches_exact(
        self, values: list[float], weights: list[float], moments: WeightedRunningMoments
    ) -> None:
        """Compare ``variance(kind="reliability")`` with the exact quotient."""
        expected = float(exact_reliability(values, weights))
        actual = moments.variance(kind="reliability")
        self.assertLessEqual(abs(actual - expected), RELATIVE * expected)

    def test_a_small_second_weight(self) -> None:
        """Weights 1 and ``e`` give exactly one half for every ``e`` down to 1e-18."""
        for exponent in (-1, -3, -6, -10, -14, -17, -18, -20, -25, -30):
            weight = 10.0**exponent
            with self.subTest(second_weight=weight):
                moments = accumulate([1.0, 2.0], [1.0, weight])
                value = moments.variance(kind="reliability")
                self.assertLessEqual(abs(value - 0.5), RELATIVE * 0.5)

    def test_one_dominant_weight_with_two_small_ones(self) -> None:
        """Weights ``1e18, 1, 1`` on 1, 2, 3 give exactly 5/4."""
        for big in (1e12, 1e16, 1e18, 1e20, 1e30):
            with self.subTest(big=big):
                moments = accumulate([1.0, 2.0, 3.0], [big, 1.0, 1.0])
                self.assert_matches_exact([1.0, 2.0, 3.0], [big, 1.0, 1.0], moments)
        moments = accumulate([1.0, 2.0, 3.0], [1e18, 1.0, 1.0])
        self.assertLessEqual(abs(moments.variance(kind="reliability") - 1.25), 1e-11)

    def test_weights_spanning_sixty_decades(self) -> None:
        """Weights from 1e-30 to 1e30 in one accumulator, in several orders."""
        values = [0.5, -1.25, 3.0, 7.5, 2.0, -4.0]
        weights = [1e-30, 1.0, 1e30, 1e-12, 1e12, 1e-5]
        orders = (
            list(range(6)),
            list(reversed(range(6))),
            [2, 0, 4, 1, 5, 3],
            [4, 2, 5, 0, 3, 1],
        )
        for order in orders:
            with self.subTest(order=order):
                vs = [values[i] for i in order]
                ws = [weights[i] for i in order]
                self.assert_matches_exact(vs, ws, accumulate(vs, ws))

    def test_weights_across_the_rescaling_limit(self) -> None:
        """Weights 1e-150 and 1e150 force the stored sums to be rescaled."""
        values = [1.0, 2.0, 3.0, 5.0]
        for weights in (
            [1e-150, 2e-150, 1e150, 3.0],
            [1e150, 3.0, 1e-150, 2e-150],
            [1e-150, 1e150, 2e-150, 3.0],
        ):
            with self.subTest(weights=weights):
                moments = accumulate(values, weights)
                self.assert_matches_exact(values, weights, moments)

    def test_pickle_state_without_the_pair_sum_is_restored(self) -> None:
        """A pickle written before the pair sum existed restores and keeps working."""
        moments = accumulate([1.0, 2.0, 3.5], [2.0, 1.0, 4.0])
        names = (
            "_count _shift _weight _weight_sq _wexp _mean _s _policy _excluded"
        ).split()
        old_state = {name: getattr(moments, name) for name in names}
        restored = WeightedRunningMoments.__new__(WeightedRunningMoments)
        restored.__setstate__((None, old_state))
        expected = float(exact_reliability([1.0, 2.0, 3.5], [2.0, 1.0, 4.0]))
        self.assertLessEqual(
            abs(restored.variance(kind="reliability") - expected), 1e-12 * expected
        )
        restored.push(4.0, 1.0)
        self.assertTrue(math.isfinite(restored.variance(kind="reliability")))

    def test_a_sweep_of_dominant_weight_ratios(self) -> None:
        """Two groups whose weight ratio runs from 1 to 1e30, both orders."""
        for exponent in range(0, 31, 3):
            ratio = 10.0**exponent
            for weights in ([ratio, 1.0, 2.0], [1.0, 2.0, ratio], [3.0, ratio, 1.0]):
                with self.subTest(ratio=ratio, weights=weights):
                    values = [1.5, -2.0, 4.0]
                    self.assert_matches_exact(
                        values, weights, accumulate(values, weights)
                    )

    def test_merge_agrees_with_one_accumulator(self) -> None:
        """Merging two halves gives the exact quotient of the concatenation."""
        values = [0.5, -1.25, 3.0, 7.5, 2.0, -4.0]
        weights = [1e-30, 1.0, 1e30, 1e-12, 1e12, 1e-5]
        for cut in range(1, 6):
            with self.subTest(cut=cut):
                left = accumulate(values[:cut], weights[:cut])
                right = accumulate(values[cut:], weights[cut:])
                self.assert_matches_exact(values, weights, left.merge(right))
                self.assert_matches_exact(values, weights, right.merge(left))

    def test_merge_of_a_single_observation_with_a_small_one(self) -> None:
        """A lone observation has no variance; merged with a small one it has 1/2."""
        first = accumulate([1.0], [1.0])
        second = accumulate([2.0], [1e-18])
        with self.assertRaises(ValueError):
            first.variance(kind="reliability")
        merged = first.merge(second)
        self.assertLessEqual(abs(merged.variance(kind="reliability") - 0.5), 1e-11)

    def test_state_round_trip_keeps_the_variance(self) -> None:
        """``from_state(to_state())`` returns the same variance, also through JSON."""
        cases = (
            ([1.0, 2.0], [1.0, 1e-18]),
            ([1.0, 2.0, 3.0], [1e18, 1.0, 1.0]),
            ([0.5, -1.25, 3.0, 7.5], [1e-30, 1.0, 1e30, 1e-12]),
            ([1.0, 2.0, 5.0], [1e-200, 3e-200, 1e-200]),
            ([1.0, 2.0, 5.0], [1e200, 3e200, 1e200]),
        )
        for values, weights in cases:
            with self.subTest(weights=weights):
                moments = accumulate(values, weights)
                state = json.loads(json.dumps(moments.to_state()))
                restored = WeightedRunningMoments.from_state(state)
                saved = moments.variance(kind="reliability")
                self.assertLessEqual(
                    abs(restored.variance(kind="reliability") - saved), 1e-14 * saved
                )
                again = restored.merge(accumulate([9.0], [1.0]))
                direct = moments.merge(accumulate([9.0], [1.0]))
                expected = direct.variance(kind="reliability")
                self.assertLessEqual(
                    abs(again.variance(kind="reliability") - expected),
                    1e-14 * expected,
                )

    def test_state_without_the_pair_field_is_still_read(self) -> None:
        """A state written before the field existed is read; the variance is close."""
        moments = accumulate([1.0, 2.0, 3.5], [2.0, 1.0, 4.0])
        state = moments.to_state()
        state = {k: v for k, v in state.items() if "pair" not in k}
        restored = WeightedRunningMoments.from_state(state)
        expected = float(exact_reliability([1.0, 2.0, 3.5], [2.0, 1.0, 4.0]))
        self.assertLessEqual(
            abs(restored.variance(kind="reliability") - expected), 1e-12 * expected
        )
        restored.push(4.0, 1.0)
        self.assertLessEqual(
            abs(
                restored.variance(kind="reliability")
                - float(exact_reliability([1.0, 2.0, 3.5, 4.0], [2.0, 1.0, 4.0, 1.0]))
            ),
            1e-12,
        )

    def test_dominated_state_without_the_pair_field_is_still_read(self) -> None:
        """A state of one dominant weight loses the field and still loads."""
        moments = accumulate([1.0, 2.0], [1.0, 1e-18])
        state = moments.to_state()
        self.assertIn("scaled_pair_weight", state)
        del state["scaled_pair_weight"]
        restored = WeightedRunningMoments.from_state(state)
        self.assertEqual(restored.count, 2)
        self.assertEqual(restored.mean, moments.mean)

    def test_ordinary_weights_keep_the_old_field_set(self) -> None:
        """Comparable weights need no pair field."""
        state = accumulate([1.0, 2.0, 4.0], [1.0, 2.0, 3.0]).to_state()
        self.assertNotIn("scaled_pair_weight", state)

    def test_inconsistent_pair_field_is_refused(self) -> None:
        """A pair sum that contradicts the two totals is not a reachable state."""
        from uncertis.stats.descriptive.accumulator_state import AccumulatorStateError

        state = accumulate([1.0, 2.0], [1.0, 1e-18]).to_state()
        state["scaled_pair_weight"] = (1.0).hex()
        with self.assertRaises(AccumulatorStateError):
            WeightedRunningMoments.from_state(state)
        state["scaled_pair_weight"] = (-1e-18).hex()
        with self.assertRaises(AccumulatorStateError):
            WeightedRunningMoments.from_state(state)

    def test_refused_where_the_denominator_is_truly_zero(self) -> None:
        """One observation, or all the weight on one, has no reliability variance."""
        single = accumulate([3.0], [2.5])
        with self.assertRaisesRegex(ValueError, "denominator is not positive"):
            single.variance(kind="reliability")
        with_zero = accumulate([3.0, 5.0], [2.5, 0.0])
        with self.assertRaisesRegex(ValueError, "denominator is not positive"):
            with_zero.variance(kind="reliability")
        with self.assertRaisesRegex(ValueError, "total weight must be positive"):
            WeightedRunningMoments().variance(kind="reliability")


class OtherKindsTest(unittest.TestCase):
    """The population and frequency variances are the exact quotients."""

    def test_population_and_frequency(self) -> None:
        """``S / W`` and ``S / (W - 1)`` for ordinary weights."""
        values = [1.0, 2.0, 4.0, 8.0]
        weights = [1.0, 2.0, 3.0, 4.0]
        moments = accumulate(values, weights)
        xs = [Fraction(v) for v in values]
        ws = [Fraction(w) for w in weights]
        total = sum(ws, Fraction(0))
        mean = sum((w * x for w, x in zip(ws, xs, strict=True)), Fraction(0)) / total
        s = sum((w * (x - mean) ** 2 for w, x in zip(ws, xs, strict=True)), Fraction(0))
        self.assertLessEqual(
            abs(moments.variance(kind="population") - float(s / total)), 1e-14
        )
        self.assertLessEqual(
            abs(moments.variance(kind="frequency") - float(s / (total - 1))), 1e-14
        )
        self.assertTrue(math.isfinite(moments.variance(kind="reliability")))


if __name__ == "__main__":
    unittest.main()
