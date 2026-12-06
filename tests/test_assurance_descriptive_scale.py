"""Accuracy of descriptive statistics against exact rational arithmetic.

Every oracle is computed from the binary64 inputs exactly as given, with
``fractions.Fraction``, and converted to a float only at the end. Tolerances
are fixed in ulps of the exact value (or a stated relative bound).
"""

from __future__ import annotations

import copy
import math
import pickle
import random
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.descriptive import (
    covariance,
    mean,
    pearson_correlation,
    standard_deviation,
    variance,
    z_scores,
)
from uncertis.stats.descriptive.order import median, quantile, trimmed_mean
from uncertis.stats.descriptive.streaming import WeightedRunningMoments

ULP_TOLERANCE = 4.0


def _ulps(got: float, exact: Fraction) -> float:
    """Return ``|got - exact|`` measured in ulps of the float nearest ``exact``."""
    if not math.isfinite(got):
        return math.inf
    unit = math.ulp(float(exact))
    return float(abs(Fraction(got) - exact) / Fraction(unit))


def _exact_mean(values: list[float]) -> Fraction:
    """Return the exact arithmetic mean of binary64 values."""
    return sum((Fraction(v) for v in values), Fraction(0)) / len(values)


def _exact_variance(values: list[float], ddof: int = 0) -> Fraction:
    """Return the exact variance with denominator ``n - ddof``."""
    center = _exact_mean(values)
    total = sum(((Fraction(v) - center) ** 2 for v in values), Fraction(0))
    return total / (len(values) - ddof)


def _exact_covariance(xs: list[float], ys: list[float], ddof: int = 0) -> Fraction:
    """Return the exact covariance with denominator ``n - ddof``."""
    cx, cy = _exact_mean(xs), _exact_mean(ys)
    total = sum(
        ((Fraction(a) - cx) * (Fraction(b) - cy) for a, b in zip(xs, ys, strict=True)),
        Fraction(0),
    )
    return total / (len(xs) - ddof)


def _exact_sqrt(value: Fraction) -> float:
    """Return a float within about one ulp of the square root of a rational.

    The rational is rescaled by an even power of two so that the float square
    root never leaves the normal range, then scaled back exactly.
    """
    if value == 0:
        return 0.0
    shift = (value.numerator.bit_length() - value.denominator.bit_length()) // 2
    scaled = value / (Fraction(4) ** shift)
    return math.ldexp(math.sqrt(float(scaled)), shift)


def _exact_correlation(xs: list[float], ys: list[float]) -> float:
    """Return the Pearson correlation from exact rational moments."""
    sxy = _exact_covariance(xs, ys)
    squared = sxy * sxy / (_exact_variance(xs) * _exact_variance(ys))
    root = _exact_sqrt(squared)
    return -root if sxy < 0 else root


def _check_scores(case: unittest.TestCase, data: list[float]) -> None:
    """Compare z-scores with exact centred deviations over the exact spread.

    The bound is ``ULP_TOLERANCE`` ulps of the largest score, because a score
    near zero carries an absolute, not relative, error.
    """
    centre = _exact_mean(data)
    spread = _exact_sqrt(_exact_variance(data))
    exact = [Fraction(float(Fraction(v) - centre) / spread) for v in data]
    bound = ULP_TOLERANCE * math.ulp(float(max(abs(e) for e in exact)))
    for z, e in zip(z_scores(data), exact, strict=True):
        case.assertLessEqual(abs(Fraction(z) - e), bound)


def _offset_samples() -> list[list[float]]:
    """Return samples with a large offset and a small integer or fractional spread."""
    samples: list[list[float]] = []
    for offset in (1e9, 1e15):
        samples.append([offset + i for i in range(10)])
        samples.append([offset + 0.37 * i for i in range(10)])
        samples.append([offset + 0.1 * i * i for i in range(7)])
    samples.append([0.1, 0.1, 0.1, 0.10000000000000002])
    return samples


def _ordinary_samples() -> list[list[float]]:
    """Return 200 seeded samples at ordinary scale."""
    rng = random.Random(20240601)
    samples = []
    for _ in range(200):
        centre = rng.uniform(-100.0, 100.0)
        spread = rng.uniform(0.1, 10.0)
        size = rng.randint(5, 60)
        samples.append([rng.gauss(centre, spread) for _ in range(size)])
    return samples


class CorrectedTwoPassTests(unittest.TestCase):
    """The centred sums must be corrected for the rounded mean."""

    def test_variance_near_constant_example(self) -> None:
        """Four nearly equal values keep the exact population variance."""
        data = [0.1, 0.1, 0.1, 0.10000000000000002]
        self.assertLessEqual(
            _ulps(variance(data), _exact_variance(data)), ULP_TOLERANCE
        )

    def test_variance_integer_offset_example(self) -> None:
        """Ten consecutive integers near 1e15 have variance exactly 8.25."""
        data = [1e15 + i for i in range(10)]
        self.assertEqual(variance(data), 8.25)

    def test_variance_large_offsets(self) -> None:
        """Offsets 1e9 and 1e15 with small spreads, for ddof 0 and 1."""
        for data in _offset_samples():
            for ddof in (0, 1):
                with self.subTest(first=data[0], size=len(data), ddof=ddof):
                    exact = _exact_variance(data, ddof)
                    self.assertLessEqual(
                        _ulps(variance(data, ddof=ddof), exact), ULP_TOLERANCE
                    )

    def test_variance_ordinary_scale_samples(self) -> None:
        """Random ordinary-scale samples stay within the ulp tolerance."""
        worst = 0.0
        for data in _ordinary_samples():
            worst = max(worst, _ulps(variance(data), _exact_variance(data)))
        self.assertLessEqual(worst, ULP_TOLERANCE)

    def test_covariance_large_offsets(self) -> None:
        """Covariance subtracts the exact mean of each centred sample."""
        for data in _offset_samples():
            partner = [2.0 * v + 0.25 * (i % 3) for i, v in enumerate(data)]
            for ddof in (0, 1):
                with self.subTest(first=data[0], size=len(data), ddof=ddof):
                    exact = _exact_covariance(data, partner, ddof)
                    got = covariance(data, partner, ddof=ddof)
                    self.assertLessEqual(_ulps(got, exact), ULP_TOLERANCE)

    def test_covariance_ordinary_scale_samples(self) -> None:
        """Random ordinary-scale pairs stay within the ulp tolerance."""
        rng = random.Random(7)
        worst = 0.0
        for data in _ordinary_samples():
            partner = [v + rng.gauss(0.0, 1.0) for v in data]
            exact = _exact_covariance(data, partner)
            worst = max(worst, _ulps(covariance(data, partner), exact))
        self.assertLessEqual(worst, ULP_TOLERANCE)

    def test_pearson_large_offsets(self) -> None:
        """Correlation of offset data matches the exact rational moments."""
        for data in _offset_samples():
            partner = [3.0 * v - 0.5 * (i % 4) for i, v in enumerate(data)]
            with self.subTest(first=data[0], size=len(data)):
                exact = _exact_correlation(data, partner)
                self.assertLessEqual(
                    _ulps(pearson_correlation(data, partner), Fraction(exact)),
                    ULP_TOLERANCE,
                )

    def test_z_scores_large_offsets(self) -> None:
        """Standardised offset data match the exact centred deviations."""
        for data in _offset_samples():
            with self.subTest(first=data[0], size=len(data)):
                _check_scores(self, data)

    def test_constant_data_has_zero_spread(self) -> None:
        """Constant data stay exactly constant after centring."""
        for value in (0.1, 1e15 + 0.125, 3.0):
            with self.subTest(value=value):
                self.assertEqual(variance([value] * 3), 0.0)
                with self.assertRaises(ValueError):
                    z_scores([value] * 3)
                with self.assertRaises(ValueError):
                    pearson_correlation([value] * 3, [1.0, 2.0, 3.0])


class ScaleSafetyTests(unittest.TestCase):
    """Spread functions must survive data far from unit scale."""

    def test_standard_deviation_tiny_and_huge(self) -> None:
        """Standard deviation of 1e-170 and 1e160 data is accurate to 2 ulps."""
        for scale in (1e-300, 1e-170, 1e-150, 1.0, 1e150, 1e160, 1e300):
            data = [scale, 2.0 * scale, 4.0 * scale]
            for ddof in (0, 1):
                with self.subTest(scale=scale, ddof=ddof):
                    exact = _exact_sqrt(_exact_variance(data, ddof))
                    got = standard_deviation(data, ddof=ddof)
                    self.assertLessEqual(
                        _ulps(got, Fraction(exact)), 2.0, msg=f"{got!r} vs {exact!r}"
                    )

    def test_variance_representable_at_small_scale(self) -> None:
        """Variance of 1e-150 data (about 1e-300) is accurate."""
        data = [1e-150, 2e-150, 4e-150]
        self.assertLessEqual(
            _ulps(variance(data), _exact_variance(data)), ULP_TOLERANCE
        )

    def test_variance_unrepresentable_is_honest(self) -> None:
        """A variance beyond the float range overflows or underflows honestly."""
        small = variance([1e-170, 2e-170, 4e-170])
        self.assertTrue(0.0 <= small < 1e-300)
        try:
            big = variance([1e160, 2e160, 4e160])
        except OverflowError:
            return
        self.assertEqual(big, math.inf)

    def test_z_scores_at_extreme_scale(self) -> None:
        """Standardised scores do not depend on a power-of-ten scale."""
        for scale in (1e-170, 1e-300, 1e160, 1e300):
            data = [scale, 2.0 * scale, 4.0 * scale, 7.0 * scale]
            with self.subTest(scale=scale):
                _check_scores(self, data)

    def test_pearson_at_extreme_scale(self) -> None:
        """Correlation of tiny and of huge samples matches the exact value."""
        base_x = [1.0, 2.0, 4.0, 3.0]
        base_y = [3.0, 5.0, 4.0, 9.0]
        for sx, sy in ((1e-170, 1e-170), (1e160, 1e160), (1e-170, 1e160)):
            xs = [v * sx for v in base_x]
            ys = [v * sy for v in base_y]
            with self.subTest(sx=sx, sy=sy):
                exact = _exact_correlation(xs, ys)
                got = pearson_correlation(xs, ys)
                self.assertLessEqual(_ulps(got, Fraction(exact)), ULP_TOLERANCE)


class OverflowSafeLocationTests(unittest.TestCase):
    """Median, quantile and mean must not overflow for finite results."""

    def test_median_of_opposite_extremes(self) -> None:
        """The median of the two float extremes is exactly zero."""
        self.assertEqual(median([-1e308, 1e308]), 0.0)
        self.assertEqual(median([1e308, -1e308]), 0.0)

    def test_quantile_between_opposite_extremes(self) -> None:
        """Interpolation between huge values of opposite sign is accurate."""
        lo, hi = -1.7e308, 1.6e308
        tolerance = 2 * math.ulp(1.7e308)
        for p in (0.0, 0.1, 0.25, 0.4999, 0.5, 0.75, 0.9, 0.99, 1.0):
            with self.subTest(p=p):
                exact = Fraction(lo) + Fraction(p) * (Fraction(hi) - Fraction(lo))
                got = quantile([lo, hi], p)
                self.assertTrue(math.isfinite(got))
                self.assertLessEqual(abs(Fraction(got) - exact), tolerance)

    def test_quantile_endpoints_and_monotonicity(self) -> None:
        """The end levels return the order statistics and the curve rises."""
        lo, hi = -1.7e308, 1.7e308
        self.assertEqual(quantile([hi, lo], 0.0), lo)
        self.assertEqual(quantile([hi, lo], 1.0), hi)
        levels = [i / 40.0 for i in range(41)]
        values = [quantile([lo, hi], p) for p in levels]
        self.assertEqual(values, sorted(values))

    def test_ordinary_interpolation_unchanged(self) -> None:
        """Ordinary data keep the plain interpolation result."""
        data = [1.0, 2.5, 4.0, 10.0]
        self.assertEqual(quantile(data, 0.3), 1.0 + (3 * 0.3) * (2.5 - 1.0))
        self.assertEqual(median(data), 3.25)

    def test_mean_whose_sum_overflows(self) -> None:
        """A finite mean is returned although the sum exceeds the float range."""
        for data in ([1e308, 1e308], [1.7e308] * 5, [1.7e308, 1.6e308, -1e300]):
            with self.subTest(data=data):
                exact = _exact_mean(data)
                self.assertLessEqual(_ulps(mean(data), exact), 1.0)

    def test_trimmed_mean_whose_sum_overflows(self) -> None:
        """The trimmed mean has the same overflow protection."""
        data = [1e308] * 4
        self.assertLessEqual(_ulps(trimmed_mean(data, 0.25), _exact_mean(data)), 1.0)

    def test_ordinary_mean_unchanged(self) -> None:
        """The ordinary mean is still the rounded exact sum over n."""
        data = [0.1, 0.2, 0.3, 1e-9]
        self.assertEqual(mean(data), math.fsum(data) / 4)


def _weighted_reference(
    pairs: list[tuple[float, float]],
) -> tuple[float, float, float, float]:
    """Return exact mean, population and reliability variance, and ESS."""
    total = sum((Fraction(w) for _, w in pairs), Fraction(0))
    centre = sum((Fraction(x) * Fraction(w) for x, w in pairs), Fraction(0)) / total
    spread = sum(
        (Fraction(w) * (Fraction(x) - centre) ** 2 for x, w in pairs), Fraction(0)
    )
    squares = sum((Fraction(w) ** 2 for _, w in pairs), Fraction(0))
    return (
        float(centre),
        float(spread / total),
        float(spread / (total - squares / total)),
        float(total * total / squares),
    )


def _close(got: float, expected: float, rel: float) -> bool:
    """Return whether two floats agree to a relative bound."""
    return abs(got - expected) <= rel * abs(expected)


class WeightScaleInvarianceTests(unittest.TestCase):
    """Weighted moments must not depend on a common factor of the weights."""

    BASE = [(1.0, 1.0), (2.0, 3.0), (5.0, 1.0)]
    SCALES = (1.0, 2.0**-600, 1e-300, 1e-170, 1e-30, 1e30, 1e160, 1e300, 2.0**900)

    def _pairs(self, scale: float) -> list[tuple[float, float]]:
        """Return the base pairs with every weight multiplied by ``scale``."""
        return [(x, w * scale) for x, w in self.BASE]

    def test_moments_invariant_to_weight_scale(self) -> None:
        """Mean, both variances and the effective size agree with exact values."""
        for scale in self.SCALES:
            pairs = self._pairs(scale)
            m, pop, rel, ess = _weighted_reference(pairs)
            with self.subTest(scale=scale):
                acc = WeightedRunningMoments(pairs)
                self.assertTrue(_close(acc.mean, m, 4e-16))
                self.assertTrue(_close(acc.variance(), pop, 1e-15))
                got = acc.variance(kind="reliability")
                self.assertTrue(_close(got, rel, 1e-15), msg=f"{got!r} vs {rel!r}")
                self.assertTrue(_close(acc.effective_sample_size, ess, 4e-16))

    def test_power_of_two_scales_agree_bitwise(self) -> None:
        """A power-of-two weight factor leaves every result unchanged."""
        ref = WeightedRunningMoments(self._pairs(1.0))
        for exponent in (-900, -300, 40, 700):
            acc = WeightedRunningMoments(self._pairs(2.0**exponent))
            with self.subTest(exponent=exponent):
                self.assertEqual(acc.mean, ref.mean)
                self.assertEqual(acc.variance(), ref.variance())
                self.assertEqual(
                    acc.variance(kind="reliability"),
                    ref.variance(kind="reliability"),
                )
                self.assertEqual(acc.effective_sample_size, ref.effective_sample_size)

    def test_total_weight_is_reported_in_input_units(self) -> None:
        """The total weight is the sum of the supplied weights."""
        for scale in (1e-170, 1e160):
            pairs = self._pairs(scale)
            acc = WeightedRunningMoments(pairs)
            with self.subTest(scale=scale):
                expected = float(sum(Fraction(w) for _, w in pairs))
                self.assertTrue(_close(acc.total_weight, expected, 4e-16))

    def test_merge_at_extreme_scale(self) -> None:
        """Merging chunks at an extreme weight scale equals the whole stream."""
        rng = random.Random(11)
        for scale in (1e-170, 1e160):
            pairs = [
                (rng.gauss(2.0, 3.0), rng.uniform(0.5, 2.0) * scale) for _ in range(40)
            ]
            m, pop, rel, ess = _weighted_reference(pairs)
            parts = [WeightedRunningMoments(pairs[i : i + 7]) for i in range(0, 40, 7)]
            merged = parts[0]
            for part in parts[1:]:
                merged = merged.merge(part)
            with self.subTest(scale=scale):
                self.assertTrue(_close(merged.mean, m, 1e-14))
                self.assertTrue(_close(merged.variance(), pop, 1e-13))
                self.assertTrue(_close(merged.variance(kind="reliability"), rel, 1e-13))
                self.assertTrue(_close(merged.effective_sample_size, ess, 1e-14))

    def test_merge_of_different_scales(self) -> None:
        """Chunks whose weights differ by a huge factor merge without error."""
        small = WeightedRunningMoments([(1.0, 1e-200), (2.0, 2e-200)])
        large = WeightedRunningMoments([(5.0, 1e100), (6.0, 3e100)])
        for merged in (small.merge(large), large.merge(small)):
            self.assertTrue(_close(merged.mean, 5.75, 1e-14))
            self.assertTrue(math.isfinite(merged.variance()))

    def test_late_huge_weight_after_tiny_first_weight(self) -> None:
        """A weight far larger than the first one does not raise."""
        acc = WeightedRunningMoments([(1.0, 1e-300), (2.0, 1e300)])
        self.assertTrue(_close(acc.mean, 2.0, 1e-14))
        self.assertTrue(math.isfinite(acc.variance()))
        self.assertTrue(_close(acc.total_weight, 1e300, 4e-16))

    def test_pickle_and_copy_keep_scale(self) -> None:
        """Pickled and copied accumulators keep returning the same moments."""
        acc = WeightedRunningMoments(self._pairs(1e-170))
        for clone in (pickle.loads(pickle.dumps(acc)), copy.deepcopy(acc)):
            self.assertEqual(clone.mean, acc.mean)
            self.assertEqual(
                clone.variance(kind="reliability"), acc.variance(kind="reliability")
            )
            self.assertEqual(clone.effective_sample_size, acc.effective_sample_size)

    def test_state_round_trip_at_ordinary_scale(self) -> None:
        """The serialised state of ordinary data survives a round trip."""
        acc = WeightedRunningMoments(self._pairs(1.0))
        state = acc.to_state()
        again = WeightedRunningMoments.from_state(state)
        self.assertEqual(again.to_state(), state)
        self.assertEqual(
            again.variance(kind="reliability"), acc.variance(kind="reliability")
        )


if __name__ == "__main__":
    unittest.main()
