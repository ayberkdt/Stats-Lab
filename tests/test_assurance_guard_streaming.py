"""Streaming accumulators must not report a wrong value or an unreadable state.

The expected values come from exact rational arithmetic on small integers
(:class:`fractions.Fraction`), so they do not depend on the code under test:

* the correlation of integer data is ``sxy / sqrt(sxx syy)`` with the sums
  formed exactly, and a positive or negative scale of a coordinate does not
  change it;
* the mean and the extremes of a stream are exact on the data themselves;
* the state of an accumulator, written by ``to_state`` and passed through JSON,
  must read back, because the reader checks only what the writer can produce.

Where a result cannot be formed in double precision the routine refuses with a
message that names the overflow or the underflow; it never returns a clipped
NaN or an infinite mean as a success.

References:
    [REF-PEBAY-2008], [EQ-STAT-STREAM-002], [EQ-STAT-STREAM-012].

"""

from __future__ import annotations

import json
import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.accumulator_state import AccumulatorStateError
from uncertis.stats.descriptive.streaming import (
    ExceedanceCounter,
    RunningCovariance,
    RunningMoments,
    WeightedRunningMoments,
)

SCALES = (
    1e-300,
    1e-200,
    1e-170,
    1e-160,
    1e-150,
    1e-100,
    1e-10,
    1.0,
    1e10,
    1e100,
    1e150,
    1e160,
    1e200,
    1e300,
)
"""Positive scales from far below to far above the square root of the range."""

XS = (1, 2, 3, 4, 5)
YS_MIXED = (2, 1, 4, 3, 5)


def exact_correlation(xs: tuple[int, ...], ys: tuple[int, ...]) -> float:
    """Return the Pearson correlation of integer data by exact sums.

    The squared correlation ``sxy**2 / (sxx * syy)`` is an exact rational; its
    square root is taken once in floating point and given the sign of ``sxy``.

    References:
        [EQ-STAT-007]. The closed form of the correlation.

    """
    n = len(xs)
    mean_x = Fraction(sum(xs), n)
    mean_y = Fraction(sum(ys), n)
    sxx = sum((x - mean_x) ** 2 for x in xs)
    syy = sum((y - mean_y) ** 2 for y in ys)
    sxy = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True))
    value = math.sqrt(float(sxy * sxy / (sxx * syy)))
    return value if sxy >= 0 else -value


def rounding_term(ys: tuple[int, ...], scale_x: float, scale_y: float) -> float:
    """Return the relative error that subnormal rounding may add to a correlation.

    Every push adds a few half-units of ``2**-1074`` to a co-moment, however
    small, so a co-moment ``c`` carries an absolute error of at most
    ``16 n 2**-1074`` and a correlation formed from the diagonal ``c`` entries
    a relative error of at most that over the smaller of them. The exact
    diagonal entries are ``sum (x - mean)**2`` of the unscaled integers times
    the squared scale, taken in rational arithmetic.

    """
    n = len(XS)
    sxx = sum((x - Fraction(sum(XS), n)) ** 2 for x in XS)
    syy = sum((y - Fraction(sum(ys), n)) ** 2 for y in ys)
    smallest = min(float(sxx) * scale_x * scale_x, float(syy) * scale_y * scale_y)
    return 16.0 * n * 2.0**-1074 / smallest if smallest > 0.0 else 0.0


def filled(
    xs: tuple[int, ...], ys: tuple[int, ...], scale_x: float, scale_y: float
) -> RunningCovariance:
    """Return an accumulator of the pairs ``(scale_x * x, scale_y * y)``."""
    accumulator = RunningCovariance(2)
    accumulator.extend(
        [(scale_x * x, scale_y * y) for x, y in zip(xs, ys, strict=True)]
    )
    return accumulator


class CorrelationScaleTests(unittest.TestCase):
    """The correlation is scale free, or refused with the true reason."""

    def check(
        self,
        ys: tuple[int, ...],
        scale_x: float,
        scale_y: float,
    ) -> str:
        """Compare with the exact value; return ``"value"`` or ``"refused"``."""
        accumulator = filled(XS, ys, scale_x, scale_y)
        sign = math.copysign(1.0, scale_x) * math.copysign(1.0, scale_y)
        expected = sign * exact_correlation(XS, ys)
        try:
            got = accumulator.correlation(0, 1)
        except ValueError as error:
            self.assertRegex(str(error), "overflow|underflow", msg=str(error))
            return "refused"
        self.assertTrue(math.isfinite(got))
        tolerance = 1e-9 + rounding_term(ys, scale_x, scale_y)
        self.assertLessEqual(
            abs(got - expected), tolerance, msg=(scale_x, scale_y, got)
        )
        return "value"

    def test_perfectly_correlated_data_never_change_sign(self) -> None:
        """``y = x`` and ``y = -x`` give plus and minus one or a refusal."""
        for scale in SCALES:
            for sign in (1.0, -1.0):
                with self.subTest(scale=scale, sign=sign):
                    self.check(XS, scale, sign * scale)

    def test_mixed_data_sweep_over_both_scales_and_signs(self) -> None:
        """An imperfect correlation is invariant under a scale of each axis."""
        for scale_x in SCALES:
            for scale_y in SCALES[::3]:
                for sign_x in (1.0, -1.0):
                    with self.subTest(scale_x=scale_x, scale_y=scale_y, sign=sign_x):
                        self.check(YS_MIXED, sign_x * scale_x, scale_y)

    def test_ordinary_and_moderately_large_scales_are_not_refused(self) -> None:
        """Where the co-moments are representable the value is returned."""
        for scale in (1e-100, 1e-10, 1.0, 1e10, 1e100, 1e150):
            for sign in (1.0, -1.0):
                with self.subTest(scale=scale, sign=sign):
                    self.assertEqual(self.check(XS, scale, sign * scale), "value")
                    self.assertEqual(self.check(YS_MIXED, scale, scale), "value")

    def test_overflowed_comoments_are_refused_naming_the_overflow(self) -> None:
        """At 1e160 the squares leave the range: no clipped NaN, a refusal."""
        for scale, sign in ((1e160, 1.0), (1e200, 1.0), (1e160, -1.0), (1e300, 1.0)):
            with self.subTest(scale=scale, sign=sign):
                accumulator = filled(XS, XS, scale, sign * scale)
                with self.assertRaisesRegex(ValueError, "overflow"):
                    accumulator.correlation(0, 1)
                with self.assertRaisesRegex(ValueError, "overflow"):
                    accumulator.correlation_matrix()

    def test_underflowed_variance_is_not_called_zero_variance(self) -> None:
        """Data with spread whose squares vanish are refused as underflow."""
        for scale in (1e-170, 1e-200, 1e-300):
            with self.subTest(scale=scale):
                accumulator = filled(XS, XS, scale, scale)
                with self.assertRaisesRegex(ValueError, "underflow"):
                    accumulator.correlation(0, 1)

    def test_constant_coordinate_is_still_zero_variance(self) -> None:
        """A coordinate that does not vary keeps the zero-variance message."""
        accumulator = filled(XS, (3, 3, 3, 3, 3), 1.0, 1.0)
        with self.assertRaisesRegex(ValueError, "zero variance"):
            accumulator.correlation(0, 1)

    def test_covariance_of_an_overflowed_comoment_is_refused(self) -> None:
        """An infinite or NaN co-moment is not returned as a covariance."""
        accumulator = filled(XS, XS, 1e160, 1e160)
        with self.assertRaisesRegex(ValueError, "overflow"):
            accumulator.covariance(0, 1)
        self.assertEqual(filled(XS, XS, 1.0, 1.0).covariance(0, 1), 2.0)

    def test_negative_and_large_indices_are_refused(self) -> None:
        """An index outside ``0 <= i < dimension`` raises ``IndexError``."""
        accumulator = filled(XS, YS_MIXED, 1.0, 1.0)
        for call in (
            lambda: accumulator.covariance(-1, 0),
            lambda: accumulator.covariance(0, -2),
            lambda: accumulator.covariance(2, 0),
            lambda: accumulator.correlation(-1, 0),
            lambda: accumulator.correlation(0, -1),
            lambda: accumulator.correlation(0, 2),
        ):
            with self.subTest(call=call), self.assertRaises(IndexError):
                call()
        self.assertAlmostEqual(
            accumulator.correlation(0, 1), exact_correlation(XS, YS_MIXED), places=12
        )


class MeanOverflowTests(unittest.TestCase):
    """The mean vector is exact where representable, otherwise refused."""

    def test_opposite_extremes_are_refused_naming_the_overflow(self) -> None:
        """The difference of the two points is not a double: refuse, keep state."""
        accumulator = RunningCovariance(2)
        accumulator.push((1.7e308, 1.0))
        with self.assertRaisesRegex(ValueError, "overflow"):
            accumulator.push((-1.7e308, 2.0))
        self.assertEqual(accumulator.count, 1)
        self.assertEqual(accumulator.mean, (1.7e308, 1.0))
        self.assertEqual(accumulator.minimum, (1.7e308, 1.0))

    def test_merge_of_opposite_extremes_is_refused(self) -> None:
        """The merge refuses where the push would."""
        left = RunningCovariance(2)
        left.push((1.7e308, 1.0))
        right = RunningCovariance(2)
        right.push((-1.7e308, 2.0))
        with self.assertRaisesRegex(ValueError, "overflow"):
            left.merge(right)

    def test_large_but_representable_means_are_exact(self) -> None:
        """Half the range apart the mean is the exact midpoint."""
        for scale in (1e100, 1e300):
            with self.subTest(scale=scale):
                accumulator = RunningCovariance(2)
                accumulator.extend([(scale, 1.0), (-scale, 2.0)])
                self.assertEqual(accumulator.mean, (0.0, 1.5))


SUBNORMAL_UNIT = 2.0**-1074


class SubnormalMeanTests(unittest.TestCase):
    """The mean of subnormal data stays inside the data range."""

    def check(self, accumulator: RunningMoments, ks: list[int]) -> None:
        """Compare with the exact mean of the integer multiples of the unit.

        The data are ``k * 2**-1074`` with integer ``k``, so their exact mean
        is ``(sum k / n) * 2**-1074``: the result must lie between the extremes
        and within one spacing of that value.

        """
        exact = Fraction(sum(ks), len(ks)) * Fraction(SUBNORMAL_UNIT)
        got = accumulator.mean
        self.assertLessEqual(min(ks) * SUBNORMAL_UNIT, got)
        self.assertLessEqual(got, max(ks) * SUBNORMAL_UNIT)
        self.assertLessEqual(abs(Fraction(got) - exact), Fraction(SUBNORMAL_UNIT))

    def test_two_smallest_subnormals(self) -> None:
        """``[5e-324, 1e-323]`` has its mean in range, not at zero."""
        self.check(RunningMoments([5e-324, 1e-323]), [1, 2])

    def test_merge_of_two_single_subnormals(self) -> None:
        """The merged accumulator is held to the same range."""
        merged = RunningMoments([5e-324]).merge(RunningMoments([1e-323]))
        self.check(merged, [1, 2])

    def test_sweep_of_subnormal_streams_and_merges(self) -> None:
        """Seeded random multiples of the unit, pushed and merged."""
        rng = random.Random(7)
        for case in range(400):
            ks = [rng.randint(1, 60) for _ in range(rng.randint(1, 8))]
            values = [k * SUBNORMAL_UNIT for k in ks]
            cut = rng.randint(0, len(ks))
            with self.subTest(case=case, ks=ks, cut=cut):
                self.check(RunningMoments(values), ks)
                merged = RunningMoments(values[:cut]).merge(
                    RunningMoments(values[cut:])
                )
                self.check(merged, ks)

    def test_restored_mean_rounded_beyond_the_maximum_is_clamped(self) -> None:
        """A state may hold a mean just outside the data (rounding is allowed).

        The reader accepts a mean within a relative ``1e-6`` of the spread of
        the extremes; the mean read back is still held to the extremes, whose
        exact values the state carries.

        """
        state = json.loads(json.dumps(RunningMoments([1.0, 2.0, 3.0]).to_state()))
        state["mean"] = (2.0 + 1e-9).hex()
        restored = RunningMoments.from_state(state)
        self.assertEqual(restored.mean, 3.0)

    def test_ordinary_data_keep_the_exact_mean(self) -> None:
        """Data far from the subnormal range are not moved."""
        for scale in (1e-200, 1.0, 1e200):
            with self.subTest(scale=scale):
                self.assertEqual(RunningMoments([scale, 3.0 * scale]).mean, 2.0 * scale)


def exact_weighted(
    pairs: list[tuple[float, float]],
) -> tuple[Fraction, Fraction]:
    """Return the exact weighted mean and population variance of float pairs.

    The floats are taken as the exact rationals they are, so the sums carry no
    rounding at all.

    References:
        [EQ-STAT-STREAM-004]. ``mean = sum w x / W`` and
        ``variance = sum w (x - mean)**2 / W``.

    """
    total = sum(Fraction(w) for _, w in pairs)
    mean = sum(Fraction(w) * Fraction(x) for x, w in pairs) / total
    variance = sum(Fraction(w) * (Fraction(x) - mean) ** 2 for x, w in pairs) / total
    return mean, variance


class WeightedMeanOverflowTests(unittest.TestCase):
    """The weighted mean is as safe as the unweighted one."""

    def test_opposite_extremes_have_the_exact_mean(self) -> None:
        """``(1.7e308, 1)`` and ``(-1.7e308, 1)`` have the mean zero."""
        accumulator = WeightedRunningMoments([(1.7e308, 1.0), (-1.7e308, 1.0)])
        self.assertEqual(accumulator.mean, 0.0)
        self.assertEqual(RunningMoments([1.7e308, -1.7e308]).mean, 0.0)

    def test_merge_of_opposite_extremes_has_the_exact_mean(self) -> None:
        """The merge forms the distance of the means from halves."""
        left = WeightedRunningMoments([(1.7e308, 1.0)])
        right = WeightedRunningMoments([(-1.7e308, 1.0)])
        self.assertEqual(left.merge(right).mean, 0.0)
        self.assertEqual(right.merge(left).mean, 0.0)

    def test_sweep_of_weights_and_magnitudes_against_exact_arithmetic(self) -> None:
        """The mean matches the exact rational value, pushed and merged."""
        for magnitude in (1e100, 1e300, 1.7e308):
            for w_a, w_b in ((1.0, 1.0), (1.0, 2.0), (3.0, 0.5)):
                for sign in (1.0, -1.0):
                    pairs = [(sign * magnitude, w_a), (-sign * magnitude, w_b)]
                    exact_mean, _ = exact_weighted(pairs)
                    with self.subTest(magnitude=magnitude, w=(w_a, w_b), sign=sign):
                        pushed = WeightedRunningMoments(pairs)
                        merged = WeightedRunningMoments(pairs[:1]).merge(
                            WeightedRunningMoments(pairs[1:])
                        )
                        for accumulator in (pushed, merged):
                            got = accumulator.mean
                            self.assertTrue(math.isfinite(got))
                            self.assertLessEqual(
                                abs(Fraction(got) - exact_mean),
                                Fraction(magnitude) * Fraction(1, 10**14),
                            )

    def test_unrepresentable_variance_is_refused_not_infinite(self) -> None:
        """A variance above the largest double raises and names it."""
        accumulator = WeightedRunningMoments([(1.7e308, 1.0), (-1.7e308, 1.0)])
        for kind in ("population", "frequency", "reliability"):
            with (
                self.subTest(kind=kind),
                self.assertRaisesRegex(
                    ValueError, "exceeds the largest double|not positive"
                ),
            ):
                accumulator.variance(kind=kind)

    def test_representable_variance_is_still_exact(self) -> None:
        """Where the variance fits, it equals the exact rational value."""
        pairs = [(1e150, 1.0), (-1e150, 3.0), (2e150, 0.5)]
        _, exact_variance = exact_weighted(pairs)
        got = WeightedRunningMoments(pairs).variance()
        self.assertLessEqual(
            abs(Fraction(got) - exact_variance), exact_variance * Fraction(1, 10**12)
        )

    def test_mean_whose_offset_from_the_first_value_overflows(self) -> None:
        """A mean far from the first value, beyond the range of the offset."""
        pairs = [(1.7e308, 1.0), (-1.7e308, 1.0), (-1.7e308, 100.0)]
        exact_mean, _ = exact_weighted(pairs)
        accumulator = WeightedRunningMoments(pairs)
        self.assertLessEqual(
            abs(Fraction(accumulator.mean) - exact_mean),
            Fraction(1.7e308) * Fraction(1, 10**14),
        )
        halves = WeightedRunningMoments(pairs[:2]).merge(
            WeightedRunningMoments(pairs[2:])
        )
        self.assertLessEqual(
            abs(Fraction(halves.mean) - exact_mean),
            Fraction(1.7e308) * Fraction(1, 10**14),
        )
        accumulator.push(1.7e308, 100.0)
        self.assertTrue(math.isfinite(accumulator.mean))


class StateRoundTripTests(unittest.TestCase):
    """Every state written by ``to_state`` is read back by ``from_state``."""

    @staticmethod
    def roundtrip(accumulator: RunningCovariance) -> RunningCovariance:
        """Pass the state through JSON and rebuild the accumulator."""
        return RunningCovariance.from_state(
            json.loads(json.dumps(accumulator.to_state()))
        )

    def test_underflowed_variance_with_a_surviving_comoment(self) -> None:
        """A variance that underflows to zero does not make the state unreadable."""
        accumulator = RunningCovariance(2)
        accumulator.extend([(0.0, 0.0), (1e-200, 1.0)])
        restored = self.roundtrip(accumulator)
        self.assertEqual(restored.to_state(), accumulator.to_state())

    def test_fuzz_over_many_magnitudes(self) -> None:
        """Seeded random data over 1e-300 ... 1e300 always round-trip."""
        rng = random.Random(20260901)
        for case in range(3000):
            dimension = rng.choice((2, 2, 3))
            count = rng.randint(2, 6)
            scales = [10.0 ** rng.randint(-300, 300) for _ in range(dimension)]
            accumulator = RunningCovariance(dimension)
            try:
                for _ in range(count):
                    accumulator.push(
                        [
                            scales[j] * rng.choice((0.0, 1.0, -1.0, rng.random()))
                            for j in range(dimension)
                        ]
                    )
            except ValueError:
                continue
            with self.subTest(case=case):
                restored = self.roundtrip(accumulator)
                self.assertEqual(restored.to_state(), accumulator.to_state())

    def test_gross_violation_is_still_refused(self) -> None:
        """A co-moment far above the Cauchy-Schwarz bound is not accepted."""
        accumulator = RunningCovariance(2)
        accumulator.extend([(1.0, 1.0), (2.0, 3.0), (4.0, 2.0)])
        state = json.loads(json.dumps(accumulator.to_state()))
        state["comoment"][0][1] = state["comoment"][1][0] = (1e6).hex()
        with self.assertRaisesRegex(AccumulatorStateError, "Cauchy-Schwarz"):
            RunningCovariance.from_state(state)
        accumulator = RunningCovariance(2)
        accumulator.extend([(0.0, 0.0), (1e-200, 1.0)])
        state = json.loads(json.dumps(accumulator.to_state()))
        state["comoment"][0][1] = state["comoment"][1][0] = (1e-100).hex()
        with self.assertRaisesRegex(AccumulatorStateError, "Cauchy-Schwarz"):
            RunningCovariance.from_state(state)


def pytest_importorskip():
    """Return ``mpmath`` or skip the calling test when it is not installed."""
    try:
        import mpmath
    except ImportError as error:
        raise unittest.SkipTest("mpmath is not installed") from error
    return mpmath


class WilsonIntervalLevelTests(unittest.TestCase):
    """The Wilson interval accepts every confidence level below one."""

    @staticmethod
    def reference(events: int, trials: int, level: float) -> tuple[float, float]:
        """Return the Wilson interval from ``mpmath`` at 60 digits.

        The critical value is ``sqrt(2) erfinv(level)`` of the exact double
        ``level``; the interval is ``(p + z^2 / 2n) / (1 + z^2 / n) +-
        z sqrt(p (1 - p) / n + z^2 / 4n^2) / (1 + z^2 / n)``.

        """
        mpmath = pytest_importorskip()
        mpmath.mp.dps = 60
        z = mpmath.sqrt(2) * mpmath.erfinv(mpmath.mpf(level))
        p = mpmath.mpf(events) / trials
        denominator = 1 + z * z / trials
        centre = (p + z * z / (2 * trials)) / denominator
        half = (
            z
            * mpmath.sqrt(p * (1 - p) / trials + z * z / (4 * trials**2))
            / denominator
        )
        return float(max(centre - half, 0)), float(min(centre + half, 1))

    def test_levels_within_rounding_of_one(self) -> None:
        """``0.9999999999999999`` once raised an internal error."""
        for level in (0.9999999999999999, 1.0 - 2.0**-53, 1.0 - 2.0**-52, 0.999999):
            for events, trials in ((3, 10), (1, 5), (50, 100)):
                with self.subTest(level=level, events=events, trials=trials):
                    counter = ExceedanceCounter()
                    for index in range(trials):
                        counter.push(index < events)
                    low, high = counter.wilson_interval(confidence=level)
                    want_low, want_high = self.reference(events, trials, level)
                    self.assertAlmostEqual(low, want_low, delta=1e-9)
                    self.assertAlmostEqual(high, want_high, delta=1e-9)

    def test_ordinary_levels_are_unchanged(self) -> None:
        """The usual 95 percent interval of 3 events in 10 trials."""
        counter = ExceedanceCounter()
        for index in range(10):
            counter.push(index < 3)
        low, high = counter.wilson_interval()
        want_low, want_high = self.reference(3, 10, 0.95)
        self.assertAlmostEqual(low, want_low, delta=1e-12)
        self.assertAlmostEqual(high, want_high, delta=1e-12)


if __name__ == "__main__":
    unittest.main()
