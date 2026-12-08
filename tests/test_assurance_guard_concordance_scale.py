"""Lin's concordance interval is dimensionless, so the unit of the data must not matter.

The expected values come from exact rational arithmetic. The sample moments,
the correlation ``r`` and the concordance ``rc`` are formed with
``fractions.Fraction`` on the sample as written; the only floating point
operations are the square root of a ratio and the final conversion. Because
``rc``, ``r`` and the variance formula depend on the data only through ratios
of second moments, the same reference holds for the sample multiplied by any
power of two.

References:
    [REF-LIN-1989], [REF-LIN-2000]. The variance formula is the one in the
    docstring of ``concordance_interval``, evaluated here in exact arithmetic.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.comparison.proficiency import concordance_interval

A = [Fraction(k, 1024) for k in (1030, 2057, 3011, 4096, 5130, 6001, 7210, 8190)]
B = [Fraction(k, 1024) for k in (1100, 2000, 3150, 4010, 5300, 5950, 7400, 8100)]


def reference(a: list[Fraction], b: list[Fraction]) -> tuple[float, float, float]:
    """Return ``(ccc, pearson, se)`` for the pairs, formed in exact arithmetic.

    References:
        [REF-LIN-2000]. Variance of the concordance correlation with ``n - 2``
        in the denominator.

    """
    n = len(a)
    mx, my = sum(a) / n, sum(b) / n
    sxx = sum((x - mx) ** 2 for x in a) / n
    syy = sum((y - my) ** 2 for y in b) / n
    sxy = sum((x - mx) * (y - my) for x, y in zip(a, b, strict=True)) / n
    r2 = sxy * sxy / (sxx * syy)
    r = float(sxy) / math.sqrt(float(sxx * syy))
    rc = 2 * sxy / (sxx + syy + (mx - my) ** 2)
    u2 = float((mx - my) ** 2) / math.sqrt(float(sxx * syy))
    rcf = float(rc)
    variance = (
        (1.0 - float(r2)) * rcf * rcf * (1.0 - rcf * rcf) / float(r2)
        + 2.0 * rcf**3 * (1.0 - rcf) * u2 / r
        - 0.5 * rcf**4 * u2 * u2 / float(r2)
    ) / (n - 2)
    return rcf, r, math.sqrt(variance)


class ConcordanceScaleTest(unittest.TestCase):
    """The interval is the same for data in any unit that keeps them finite."""

    def check(self, exponent: int, sign: int = 1) -> None:
        """Compare the result at ``sign * 2**exponent`` with the exact reference."""
        scale = Fraction(2) ** exponent * sign
        a = [float(x * scale) for x in A]
        b = [float(x * scale) for x in B]
        got = concordance_interval(a, b)
        ccc, pearson, se = reference(A, B)
        self.assertAlmostEqual(got.ccc / ccc, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.pearson / pearson, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.se / se, 1.0, delta=1e-9)
        z = math.atanh(ccc)
        se_z = se / (1.0 - ccc * ccc)
        self.assertAlmostEqual(got.z / z, 1.0, delta=1e-12)
        self.assertAlmostEqual(got.se_z / se_z, 1.0, delta=1e-9)
        self.assertLess(got.interval[0], got.ccc)
        self.assertGreater(got.interval[1], got.ccc)

    def test_ordinary_magnitude_matches_exact_reference(self) -> None:
        """At data of size one the result agrees with the exact reference."""
        self.check(0)

    def test_large_units(self) -> None:
        """Data near 1e100, 1e160 and 1e300 give the same dimensionless result."""
        for exponent in (332, 531, 996):
            with self.subTest(exponent=exponent):
                self.check(exponent)

    def test_small_units(self) -> None:
        """Data near 1e-100, 1e-160 and 1e-300 give the same dimensionless result."""
        for exponent in (-332, -531, -1000):
            with self.subTest(exponent=exponent):
                self.check(exponent)

    def test_negative_unit(self) -> None:
        """A common sign flip leaves the result unchanged."""
        for exponent in (0, 332, -332):
            with self.subTest(exponent=exponent):
                self.check(exponent, sign=-1)

    def test_power_of_two_scaling_is_bitwise_exact(self) -> None:
        """Scaling by an exact power of two inside the safe range changes no bit."""
        base = concordance_interval([float(x) for x in A], [float(x) for x in B])
        for exponent in (-40, 40):
            with self.subTest(exponent=exponent):
                scale = 2.0**exponent
                got = concordance_interval(
                    [float(x) * scale for x in A], [float(x) * scale for x in B]
                )
                self.assertEqual(got, base)

    def test_perfect_concordance_far_from_unit(self) -> None:
        """Identical readings in a huge unit give the point interval."""
        a = [1e200, 2e200, 3.5e200, 4e200]
        got = concordance_interval(a, list(a))
        self.assertEqual(got.interval, (1.0, 1.0))
        self.assertEqual(got.ccc, 1.0)

    def test_negative_correlation_still_refused(self) -> None:
        """A negative correlation in a huge unit still names its true reason."""
        a = [1e200, 2e200, 3.5e200, 4e200]
        b = [4e200, 3.5e200, 2e200, 1e200]
        with self.assertRaisesRegex(ValueError, "positive Pearson"):
            concordance_interval(a, b)

    def test_constant_sample_still_refused(self) -> None:
        """A constant sample in a tiny unit is constant, not underflowed."""
        with self.assertRaisesRegex(ValueError, "constant"):
            concordance_interval([1e-300] * 4, [1e-300, 2e-300, 3e-300, 5e-300])


if __name__ == "__main__":
    unittest.main()
