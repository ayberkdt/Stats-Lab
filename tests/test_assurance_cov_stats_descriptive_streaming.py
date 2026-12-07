"""Guard branches of the streaming accumulators.

Empty accumulators must refuse every summary that needs data, constructor and
merge arguments must be refused by type and reason, and a saved state that no
sequence of pushes could have produced must be rejected by ``from_state``.
Expected values are hand derivations in the docstrings or exact rational
arithmetic (``fractions.Fraction``) over the stored floats.

References:
    [REF-WELFORD-1962], [REF-CHAN-GOLUB-LEVEQUE-1983], [REF-PEBAY-2008],
    [REF-WILSON-1927].

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.accumulator_state import (
    AccumulatorStateError,
    encode_float,
)
from uncertis.stats.descriptive.streaming import (
    ExceedanceCounter,
    P2Quantile,
    ReservoirSampler,
    RunningCovariance,
    RunningMoments,
    WeightedRunningMoments,
    run_until,
)


def slot_state(accumulator):
    """Return the slot mapping that pickling would store for ``accumulator``."""
    return accumulator.__reduce_ex__(2)[2][1]


class RunningMomentsGuardTests(unittest.TestCase):
    """Guards of ``RunningMoments``."""

    def test_ddof_must_be_an_integer(self) -> None:
        """A float or boolean ``ddof`` is a TypeError, not silently truncated."""
        moments = RunningMoments([1.0, 2.0, 3.0])
        with self.assertRaisesRegex(TypeError, "ddof must be an integer"):
            moments.variance(ddof=1.0)
        with self.assertRaisesRegex(TypeError, "ddof must be an integer"):
            moments.variance(ddof=True)

    def test_merge_refuses_a_foreign_type(self) -> None:
        """Only another ``RunningMoments`` can be merged."""
        with self.assertRaisesRegex(TypeError, "must be a RunningMoments"):
            RunningMoments([1.0]).merge([1.0])

    def test_kurtosis_of_constant_data_is_refused(self) -> None:
        """Four equal values have zero variance, so the kurtosis ratio is 0/0."""
        with self.assertRaisesRegex(ValueError, "kurtosis is undefined"):
            RunningMoments([2.0, 2.0, 2.0, 2.0]).excess_kurtosis()

    def test_repr_of_an_empty_accumulator(self) -> None:
        """An empty accumulator prints its count and no mean."""
        self.assertEqual(repr(RunningMoments()), "RunningMoments(count=0)")

    def test_repr_of_an_empty_accumulator_reports_exclusions(self) -> None:
        """Excluded non-finite values are announced even with no finite value."""
        moments = RunningMoments([math.nan], nonfinite="count")
        self.assertEqual(repr(moments), "RunningMoments(count=0, nonfinite_excluded=1)")

    def test_merge_of_far_apart_data_keeps_mean_and_variance(self) -> None:
        """Merging {0, 1, 2} with {1e60, 1e60} rescales the small side.

        The gap of the first observations has binary exponent 200, more than
        128 above the scale of the first side, so the merged scale is moved to
        the gap. The reference is the exact rational mean and population
        variance of the five stored floats; the pairwise formulas lose only a
        few units in the last place, so 1e-12 relative is ample.
        """
        merged = RunningMoments([0.0, 1.0, 2.0]).merge(RunningMoments([1e60, 1e60]))
        values = [Fraction(v) for v in (0.0, 1.0, 2.0, 1e60, 1e60)]
        mean = sum(values) / 5
        variance = sum((v - mean) ** 2 for v in values) / 5
        self.assertAlmostEqual(merged.mean / float(mean), 1.0, delta=1e-12)
        self.assertAlmostEqual(merged.variance() / float(variance), 1.0, delta=1e-12)
        self.assertEqual((merged.minimum, merged.maximum), (0.0, 1e60))

    def test_setstate_accepts_a_plain_mapping(self) -> None:
        """A dictionary of slot values restores the accumulator."""
        original = RunningMoments([1.0, 2.0, 6.0])
        restored = RunningMoments.__new__(RunningMoments)
        restored.__setstate__(dict(slot_state(original)))
        self.assertEqual(restored.count, 3)
        self.assertEqual(restored.mean, original.mean)
        self.assertEqual(restored.variance(), original.variance())

    def test_setstate_refuses_an_unknown_state(self) -> None:
        """A state that is neither a pair nor a mapping is a TypeError."""
        restored = RunningMoments.__new__(RunningMoments)
        with self.assertRaisesRegex(TypeError, "unsupported accumulator state"):
            restored.__setstate__("not a state")

    def test_from_state_one_observation_needs_equal_extremes(self) -> None:
        """After one observation 5.0 the minimum and maximum both equal 5.0."""
        state = RunningMoments([5.0]).to_state()
        state["minimum"] = encode_float(4.0)
        with self.assertRaisesRegex(
            AccumulatorStateError, "equal the single observation"
        ):
            RunningMoments.from_state(state)
        state = RunningMoments([5.0]).to_state()
        state["maximum"] = encode_float(6.0)
        with self.assertRaisesRegex(
            AccumulatorStateError, "equal the single observation"
        ):
            RunningMoments.from_state(state)


class WeightedRunningMomentsGuardTests(unittest.TestCase):
    """Guards of ``WeightedRunningMoments``."""

    def test_merge_refuses_a_foreign_type(self) -> None:
        """Only another ``WeightedRunningMoments`` can be merged."""
        with self.assertRaisesRegex(TypeError, "must be a WeightedRunningMoments"):
            WeightedRunningMoments().merge(RunningMoments())

    def test_empty_accumulator_refuses_every_summary(self) -> None:
        """With total weight zero no mean, variance or sample size exists."""
        empty = WeightedRunningMoments()
        with self.assertRaisesRegex(ValueError, "total weight must be positive"):
            _ = empty.effective_sample_size
        with self.assertRaisesRegex(ValueError, "total weight must be positive"):
            _ = empty.mean
        with self.assertRaisesRegex(ValueError, "total weight must be positive"):
            empty.variance()


class RunningCovarianceGuardTests(unittest.TestCase):
    """Guards of ``RunningCovariance``."""

    def test_dimension_must_be_positive(self) -> None:
        """A zero-length vector has no covariance."""
        with self.assertRaisesRegex(ValueError, "dimension must be positive"):
            RunningCovariance(0)

    def test_dimension_property(self) -> None:
        """The dimension is the length given at construction."""
        self.assertEqual(RunningCovariance(3).dimension, 3)

    def test_merge_refuses_a_foreign_type_and_other_dimensions(self) -> None:
        """Merging needs another ``RunningCovariance`` of equal dimension."""
        with self.assertRaisesRegex(TypeError, "must be a RunningCovariance"):
            RunningCovariance(2).merge(RunningMoments())
        with self.assertRaisesRegex(ValueError, "dimensions differ"):
            RunningCovariance(2).merge(RunningCovariance(3))

    def test_empty_accumulator_refuses_every_summary(self) -> None:
        """With no vector there is no mean, extreme, covariance or correlation."""
        empty = RunningCovariance(2)
        for action in (
            lambda: empty.mean,
            lambda: empty.minimum,
            lambda: empty.maximum,
            empty.covariance,
            empty.correlation,
        ):
            with self.assertRaisesRegex(ValueError, "at least 1 observation"):
                action()

    def test_correlation_with_a_constant_coordinate_is_refused(self) -> None:
        """Coordinate 1 is constant, so the correlation divides by zero."""
        accumulator = RunningCovariance(2)
        accumulator.extend([(1.0, 3.0), (2.0, 3.0), (4.0, 3.0)])
        with self.assertRaisesRegex(ValueError, "undefined for zero variance"):
            accumulator.correlation()

    def test_maximum_of_a_restored_state_without_extremes(self) -> None:
        """A state written before extremes existed leaves them unknown."""
        accumulator = RunningCovariance(2)
        accumulator.extend([(1.0, 2.0), (3.0, 5.0)])
        slots = dict(slot_state(accumulator))
        del slots["_min"], slots["_max"]
        restored = RunningCovariance.__new__(RunningCovariance)
        restored.__setstate__(slots)
        self.assertFalse(restored.extremes_known)
        with self.assertRaisesRegex(ValueError, "extremes are unknown"):
            _ = restored.maximum
        with self.assertRaisesRegex(ValueError, "extremes are unknown"):
            _ = restored.minimum

    def test_from_state_of_an_empty_accumulator_must_be_zero(self) -> None:
        """Count zero allows no nonzero co-moment and no extremes."""
        state = RunningCovariance(2).to_state()
        state["comoment"] = [
            [encode_float(1.0), encode_float(0.0)],
            [encode_float(0.0), encode_float(0.0)],
        ]
        with self.assertRaisesRegex(AccumulatorStateError, "must be zero for an empty"):
            RunningCovariance.from_state(state)
        state = RunningCovariance(2).to_state()
        state["minimum"] = [encode_float(0.0), encode_float(0.0)]
        state["maximum"] = [encode_float(0.0), encode_float(0.0)]
        with self.assertRaisesRegex(AccumulatorStateError, "must be null for an empty"):
            RunningCovariance.from_state(state)

    def test_from_state_one_vector_has_zero_mean_offset(self) -> None:
        """After one vector the mean offset is exactly zero."""
        accumulator = RunningCovariance(2)
        accumulator.push((1.0, 2.0))
        state = accumulator.to_state()
        state["mean"] = [encode_float(0.5), encode_float(0.0)]
        with self.assertRaisesRegex(AccumulatorStateError, "zero after one vector"):
            RunningCovariance.from_state(state)


class SamplingAccumulatorGuardTests(unittest.TestCase):
    """Guards of the quantile, reservoir and exceedance accumulators."""

    def test_p2_estimate_of_an_empty_stream_is_refused(self) -> None:
        """No observation, no quantile."""
        with self.assertRaisesRegex(ValueError, "at least 1 observation"):
            P2Quantile(0.5).estimate()

    def test_reservoir_capacity_must_be_positive(self) -> None:
        """A reservoir of size zero holds nothing."""
        with self.assertRaisesRegex(ValueError, "capacity must be positive"):
            ReservoirSampler(0)

    def test_reservoir_reports_capacity_and_items_seen(self) -> None:
        """Pushing five values into a reservoir of two counts all five."""
        reservoir = ReservoirSampler(2, seed=7)
        reservoir.extend([1.0, 2.0, 3.0, 4.0, 5.0])
        self.assertEqual(reservoir.capacity, 2)
        self.assertEqual(reservoir.count, 5)
        self.assertEqual(len(reservoir.sample), 2)

    def test_exceedance_merge_refuses_a_foreign_type(self) -> None:
        """Only another ``ExceedanceCounter`` can be merged."""
        with self.assertRaisesRegex(TypeError, "must be an ExceedanceCounter"):
            ExceedanceCounter().merge(RunningMoments())

    def test_exceedance_without_trials_has_no_proportion(self) -> None:
        """Proportion and standard error need at least one trial."""
        counter = ExceedanceCounter()
        with self.assertRaisesRegex(ValueError, "at least one trial"):
            _ = counter.proportion
        with self.assertRaisesRegex(ValueError, "at least one trial"):
            counter.standard_error()

    def test_wilson_confidence_must_be_inside_the_unit_interval(self) -> None:
        """Confidence 0 and 1 are refused; the level is two-sided and open."""
        counter = ExceedanceCounter()
        counter.extend([True, False])
        for level in (0.0, 1.0, 1.5):
            with self.assertRaisesRegex(ValueError, "strictly between zero and one"):
                counter.wilson_interval(confidence=level)


class RunUntilGuardTests(unittest.TestCase):
    """Argument validation of ``run_until``."""

    def test_each_argument_is_checked_with_its_own_reason(self) -> None:
        """Every invalid argument is refused with a message naming it."""
        data = [1.0, 2.0, 3.0, 4.0]
        cases = (
            ({"target_relative_error": 0.0}, "target_relative_error must be positive"),
            (
                {"target_relative_error": 0.1, "min_samples": 1},
                "min_samples must be at least two",
            ),
            (
                {"target_relative_error": 0.1, "min_samples": 5, "max_samples": 4},
                "max_samples must be at least min_samples",
            ),
            (
                {"target_relative_error": 0.1, "check_every": 0},
                "check_every must be positive",
            ),
        )
        for kwargs, reason in cases:
            with self.subTest(reason=reason):
                options = {"max_samples": 10, "min_samples": 2, **kwargs}
                with self.assertRaisesRegex(ValueError, reason):
                    run_until(data, **options)


if __name__ == "__main__":
    unittest.main()
