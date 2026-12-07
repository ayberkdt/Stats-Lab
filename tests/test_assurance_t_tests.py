"""Offsets, extreme scales and confidence levels near one in the t tests.

References: the t statistic is evaluated in exact rational arithmetic on the
float inputs (``fractions.Fraction``), and its square root is rounded once. A
p-value is compared only through the statistic that has been checked against
that exact value, and across scales through the same law at the unscaled data,
so the p-value checks are consistency checks rather than independent values.
The Wilson bounds use the closed form with the normal quantile taken at 100
digits from ``mpmath``.
"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.stats.inference.testing.confidence import (
    normal_mean_confidence_interval,
    student_t_mean_confidence_interval,
    wilson_score_interval,
)
from uncertis.stats.inference.testing.parametric import (
    one_sample_t_test,
    paired_t_test,
    two_sample_t_test,
)

try:
    import mpmath
except ImportError:  # only the Wilson quantile references need mpmath
    mpmath = None

_SCALES = (1e-300, 1e-170, 1e-160, 1e-155, 1e-150, 1e150, 1e155, 1e160, 1e170, 1e300)


def _mean_var(values: list[Fraction]) -> tuple[Fraction, Fraction]:
    """Return the exact mean and unbiased variance of rational values."""
    n = len(values)
    mean = sum(values) / n
    return mean, sum((v - mean) ** 2 for v in values) / (n - 1)


def _exact_t(numerator: Fraction, squared_error: Fraction) -> float:
    """Return ``numerator / sqrt(squared_error)`` from exact rationals."""
    ratio = numerator * numerator / squared_error
    magnitude = math.sqrt(float(ratio))
    return math.copysign(magnitude, float(numerator))


def _one_sample_exact(xs: list[float], null: float) -> float:
    """Return the exact one-sample t statistic of float inputs."""
    values = [Fraction(v) for v in xs]
    mean, var = _mean_var(values)
    return _exact_t(mean - Fraction(null), var / len(xs))


def _base(seed: int = 4, size: int = 20) -> list[float]:
    """Return a standard normal sample."""
    rng = random.Random(seed)
    return [rng.gauss(0.0, 1.0) for _ in range(size)]


def _close(value: float, reference: float, tolerance: float) -> bool:
    """Return whether two floats agree to a relative tolerance."""
    return abs(value - reference) <= tolerance * abs(reference)


class OffsetOneSampleTest(unittest.TestCase):
    """The numerator is formed from one exact sum, not from a rounded mean."""

    def test_statistic_matches_exact_value_for_offsets(self) -> None:
        """The one-sample statistic equals the exact value at every offset."""
        for offset in (0.0, 1e8, 1e12, 1e15):
            xs = [offset + v for v in _base()]
            null = offset + 0.1
            with self.subTest(offset=offset):
                result = one_sample_t_test(xs, null_mean=null)
                self.assertTrue(
                    _close(result.statistic, _one_sample_exact(xs, null), 1e-12),
                    (result.statistic, _one_sample_exact(xs, null)),
                )

    def test_paired_matches_exact_value_for_offsets(self) -> None:
        """The paired statistic equals the exact value at every offset."""
        for offset in (0.0, 1e8, 1e12, 1e15):
            xs = [offset + v for v in _base(4)]
            ys = [offset + v for v in _base(5)]
            null = 0.05
            with self.subTest(offset=offset):
                diffs = [Fraction(x) - Fraction(y) for x, y in zip(xs, ys, strict=True)]
                mean, var = _mean_var(diffs)
                reference = _exact_t(mean - Fraction(null), var / len(xs))
                result = paired_t_test(xs, ys, null_difference=null)
                self.assertTrue(
                    _close(result.statistic, reference, 1e-12),
                    (result.statistic, reference),
                )

    def test_two_sample_matches_exact_value_for_offsets(self) -> None:
        """Both two-sample statistics equal the exact value at every offset."""
        for offset in (0.0, 1e8, 1e12, 1e15):
            a = [offset + v for v in _base(9, 15)]
            b = [offset + 0.3 + v for v in _base(10, 12)]
            null = 0.2
            ma, va = _mean_var([Fraction(v) for v in a])
            mb, vb = _mean_var([Fraction(v) for v in b])
            with self.subTest(offset=offset):
                welch = _exact_t(ma - mb - Fraction(null), va / len(a) + vb / len(b))
                pooled = ((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2)
                student = _exact_t(
                    ma - mb - Fraction(null),
                    pooled * (Fraction(1, len(a)) + Fraction(1, len(b))),
                )
                got = two_sample_t_test(a, b, null_difference=null)
                self.assertTrue(_close(got.statistic, welch, 1e-12))
                got = two_sample_t_test(
                    a, b, equal_variances=True, null_difference=null
                )
                self.assertTrue(_close(got.statistic, student, 1e-12))


class ScaleTTest(unittest.TestCase):
    """The statistic, degrees of freedom and p-value do not depend on units."""

    def test_one_sample_scale_invariance(self) -> None:
        """Statistic, df, p-value, and estimates are consistent across scales."""
        base = _base()
        reference = one_sample_t_test(base, null_mean=0.1)
        for scale in _SCALES:
            xs = [v * scale for v in base]
            null = 0.1 * scale
            with self.subTest(scale=scale):
                result = one_sample_t_test(xs, null_mean=null)
                self.assertTrue(
                    _close(result.statistic, _one_sample_exact(xs, null), 1e-12)
                )
                self.assertEqual(result.df, reference.df)
                self.assertTrue(_close(result.p_value, reference.p_value, 1e-9))
                self.assertTrue(
                    _close(result.estimate, reference.estimate * scale, 1e-12)
                )
                self.assertTrue(
                    _close(
                        result.standard_error,
                        reference.standard_error * scale,
                        1e-12,
                    )
                )
                self.assertTrue(
                    _close(
                        result.confidence_interval.lower,
                        reference.confidence_interval.lower * scale,
                        1e-12,
                    )
                )
                self.assertEqual(result.null_value, null)
                self.assertTrue(
                    _close(result.effect_size, reference.effect_size, 1e-12)
                )

    def test_two_sample_scale_invariance(self) -> None:
        """The two-sample statistic and df are consistent across scales."""
        base = _base()
        a0, b0 = base[:10], [v + 1.0 for v in base[10:]]
        for equal in (False, True):
            reference = two_sample_t_test(a0, b0, equal_variances=equal)
            for scale in _SCALES:
                a = [v * scale for v in a0]
                b = [v * scale for v in b0]
                with self.subTest(scale=scale, equal=equal):
                    result = two_sample_t_test(a, b, equal_variances=equal)
                    ma, va = _mean_var([Fraction(v) for v in a])
                    mb, vb = _mean_var([Fraction(v) for v in b])
                    if equal:
                        pooled = (9 * va + 9 * vb) / 18
                        err = pooled * Fraction(1, 5)
                    else:
                        err = va / 10 + vb / 10
                    self.assertTrue(
                        _close(result.statistic, _exact_t(ma - mb, err), 1e-12)
                    )
                    self.assertTrue(_close(result.df, reference.df, 1e-12))
                    self.assertTrue(_close(result.p_value, reference.p_value, 1e-9))
                    self.assertTrue(
                        _close(result.estimate, reference.estimate * scale, 1e-12)
                    )

    def test_paired_scale_invariance(self) -> None:
        """The paired statistic and df are consistent across scales."""
        a0, b0 = _base(4), _base(5)
        reference = paired_t_test(a0, b0)
        for scale in _SCALES:
            a = [v * scale for v in a0]
            b = [v * scale for v in b0]
            with self.subTest(scale=scale):
                result = paired_t_test(a, b)
                self.assertTrue(_close(result.statistic, reference.statistic, 1e-9))
                self.assertEqual(result.df, reference.df)
                self.assertTrue(_close(result.p_value, reference.p_value, 1e-8))

    def test_constant_sample_still_refused(self) -> None:
        """A constant sample is refused at every scale."""
        for scale in (1.0, 1e-300, 1e300):
            with self.subTest(scale=scale):
                with self.assertRaisesRegex(ValueError, "zero variance"):
                    one_sample_t_test([2.0 * scale] * 4)
                with self.assertRaisesRegex(ValueError, "constant"):
                    two_sample_t_test([scale] * 3, [2.0 * scale] * 3)

    def test_unrepresentable_statistic_is_a_value_error(self) -> None:
        """A statistic beyond the double range is a ValueError."""
        with self.assertRaises(ValueError):
            one_sample_t_test([1e-300, 2e-300, 4e-300], null_mean=1e300)


@unittest.skipIf(mpmath is None, "mpmath is not installed")
class NearOneConfidenceTest(unittest.TestCase):
    """The normal quantile comes from the tail ``(1 - c) / 2``."""

    @staticmethod
    def _quantile(confidence: float) -> mpmath.mpf:
        """Return the 100-digit normal quantile at a two-sided level."""
        mpmath.mp.dps = 100
        tail = (1 - mpmath.mpf(confidence)) / 2
        return mpmath.sqrt(2) * mpmath.erfinv(1 - 2 * tail)

    @staticmethod
    def _wilson(k: int, n: int, z: mpmath.mpf) -> tuple[mpmath.mpf, mpmath.mpf]:
        """Return the Wilson bounds for a given quantile."""
        p = mpmath.mpf(k) / n
        d = 1 + z * z / n
        centre = (p + z * z / (2 * n)) / d
        half = z * mpmath.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return centre - half, centre + half

    def test_wilson_levels(self) -> None:
        """Wilson bounds match the closed form at confidence close to one."""
        for confidence in (0.5, 0.95, 1 - 1e-6, 1 - 1e-12):
            z = self._quantile(confidence)
            lo, hi = self._wilson(3, 10, z)
            with self.subTest(confidence=confidence):
                got = wilson_score_interval(3, 10, confidence=confidence)
                self.assertLessEqual(abs(got.lower - float(lo)), 1e-12 * float(lo))
                self.assertLessEqual(abs(got.upper - float(hi)), 1e-12 * float(hi))

    def test_normal_mean_interval_levels(self) -> None:
        """The normal interval uses the quantile of the tail probability."""
        xs = [1.0, 2.0, 4.0, 8.0]
        for confidence in (0.5, 0.95, 1 - 1e-6, 1 - 1e-12):
            z = self._quantile(confidence)
            mean = sum(xs) / 4
            sd = float(mpmath.sqrt(sum((mpmath.mpf(v) - mean) ** 2 for v in xs) / 3))
            half = float(z) * sd / 2.0
            with self.subTest(confidence=confidence):
                got = normal_mean_confidence_interval(xs, confidence=confidence)
                self.assertLessEqual(abs(got.upper - (mean + half)), 1e-12 * half)

    def test_t_interval_is_symmetric_at_high_confidence(self) -> None:
        """The t interval is symmetric about the mean at confidence near one."""
        xs = [1.0, 2.0, 4.0, 8.0]
        got = student_t_mean_confidence_interval(xs, confidence=1 - 1e-12)
        mean = sum(xs) / 4
        self.assertLessEqual(
            abs((got.upper - mean) - (mean - got.lower)), 1e-9 * (got.upper - mean)
        )

    @staticmethod
    def _t3_critical(confidence: float) -> mpmath.mpf:
        """Return the two-sided critical value of Student's t with 3 degrees.

        The survival function of the law with three degrees of freedom has the
        closed form ``1/2 - (u / (1 + u^2) + atan u) / pi`` with ``u = t / sqrt(3)``;
        it is inverted at 100 digits from the tail ``(1 - c) / 2``.
        """
        mpmath.mp.dps = 100
        tail = (1 - mpmath.mpf(confidence)) / 2

        def survival(t: mpmath.mpf) -> mpmath.mpf:
            """Return the upper tail probability at ``t``."""
            u = t / mpmath.sqrt(3)
            return mpmath.mpf(1) / 2 - (u / (1 + u * u) + mpmath.atan(u)) / mpmath.pi

        low, high = mpmath.mpf(1), mpmath.mpf(10) ** 7
        for _ in range(400):
            mid = (low + high) / 2
            if survival(mid) > tail:
                low = mid
            else:
                high = mid
        return (low + high) / 2

    def test_t_intervals_use_the_tail_probability(self) -> None:
        """The t-test and t mean intervals take their critical value from the tail."""
        xs = [1.0, 2.0, 4.0, 8.0]
        mean = sum(xs) / 4
        sd = float(mpmath.sqrt(sum((mpmath.mpf(v) - mean) ** 2 for v in xs) / 3))
        for confidence in (0.95, 1 - 1e-6, 1 - 1e-12):
            half = float(self._t3_critical(confidence)) * sd / 2.0
            with self.subTest(confidence=confidence):
                mean_interval = student_t_mean_confidence_interval(
                    xs, confidence=confidence
                )
                self.assertLessEqual(
                    abs(mean_interval.upper - (mean + half)), 1e-9 * half
                )
                test_interval = one_sample_t_test(
                    xs, confidence=confidence
                ).confidence_interval
                self.assertLessEqual(
                    abs(test_interval.upper - (mean + half)), 1e-9 * half
                )
                self.assertLessEqual(
                    abs(test_interval.lower - (mean - half)), 1e-9 * half
                )


if __name__ == "__main__":
    unittest.main()
