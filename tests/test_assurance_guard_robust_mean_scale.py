"""Robust means must follow the unit and the offset of the data.

Catoni's estimate is the root ``theta`` of ``sum_i psi(a (x_i - theta))`` with
``psi(x) = sign(x) log(1 + |x| + x^2/2)``. The unit-scale root below comes from
a bisection written in this file (it uses neither the library's root finder nor
its scaling), on the exact definition of the default scale
``a = sqrt(2 log(1/delta) / (n v))`` with ``v`` the exact sample variance (a
``Fraction``). Multiplying the data by ``c`` multiplies the root by ``c`` and
``v`` by ``c^2`` and divides ``a`` by ``c``. Adding an offset ``c`` to data that
are multiples of 1/1024 keeps them exact doubles, so the estimate must be the
double nearest to ``c + theta``: its error is at most half a unit in the last
place of the estimate. The median of means is checked against the exact
median of the exact block means.

References:
    [REF-CATONI-2012] for the estimator, [REF-LUGOSI-MENDELSON-2019] for the
    median of means.

"""

from __future__ import annotations

import math
import sys
import unittest
from fractions import Fraction

from uncertis.stats.descriptive.robust_mean import catoni_mean, median_of_means

X = [1.5, -0.25, 3.0, 2.25, -1.75, 0.5, 2.0, 3.5, -0.75, 1.0, 9.0, -6.0]
N = len(X)
DELTA = 0.1
SCALES = (0, 66, -66, 200, -200, 332, -332, 500, -500, 505, -505)
FRACTIONS = [Fraction(v) for v in X]
MEAN = sum(FRACTIONS) / N
VARIANCE = float(sum((v - MEAN) ** 2 for v in FRACTIONS) / (N - 1))
DEFAULT_SCALE = math.sqrt(2.0 * math.log(1.0 / DELTA) / (N * VARIANCE))


def psi(z: float) -> float:
    """Return Catoni's influence function."""
    return math.copysign(math.log1p(abs(z) + 0.5 * z * z), z)


def bisect_root(a: float, values: list[float] = X) -> float:
    """Return the root of ``sum psi(a (x - theta))`` by plain bisection."""
    low, high = min(values), max(values)
    for _ in range(200):
        mid = 0.5 * (low + high)
        if math.fsum(psi(a * (x - mid)) for x in values) > 0.0:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


ROOT = bisect_root(DEFAULT_SCALE)


class CatoniScaleTests(unittest.TestCase):
    """The estimate and its default scale have the right units."""

    def test_unit_scale_matches_the_definition(self) -> None:
        """Estimate, scale and variance bound agree with the closed forms."""
        result = catoni_mean(X, delta=DELTA)
        self.assertAlmostEqual(result.estimate, ROOT, delta=1e-10)
        self.assertAlmostEqual(result.scale / DEFAULT_SCALE, 1.0, delta=1e-13)
        self.assertAlmostEqual(result.variance_bound / VARIANCE, 1.0, delta=1e-13)
        self.assertTrue(result.variance_estimated)
        self.assertTrue(result.converged)

    def test_scale_sweep_with_the_default_bound(self) -> None:
        """Data times ``2**k``: estimate times ``2**k``, scale over ``2**k``."""
        for k in SCALES:
            with self.subTest(k=k):
                result = catoni_mean([math.ldexp(v, k) for v in X], delta=DELTA)
                self.assertAlmostEqual(
                    math.ldexp(result.estimate, -k), ROOT, delta=1e-10
                )
                self.assertAlmostEqual(
                    math.ldexp(result.scale, k) / DEFAULT_SCALE, 1.0, delta=1e-12
                )
                self.assertAlmostEqual(
                    math.ldexp(result.variance_bound, -2 * k) / VARIANCE,
                    1.0,
                    delta=1e-12,
                )
                self.assertTrue(result.converged)

    def test_small_data_with_a_subnormal_variance(self) -> None:
        """The estimate is right where the variance is not representable."""
        for k in (-531, -664, -997):
            with self.subTest(k=k):
                result = catoni_mean([math.ldexp(v, k) for v in X], delta=DELTA)
                self.assertAlmostEqual(
                    math.ldexp(result.estimate, -k), ROOT, delta=1e-10
                )
                self.assertAlmostEqual(
                    math.ldexp(result.scale, k) / DEFAULT_SCALE, 1.0, delta=1e-12
                )

    def test_supplied_variance_bound_scales_as_the_square(self) -> None:
        """A bound ``c^2 v`` for data times ``c`` gives the same relative result."""
        bound = 3.0
        unit = catoni_mean(X, variance_bound=bound, delta=DELTA)
        for k in SCALES:
            with self.subTest(k=k):
                result = catoni_mean(
                    [math.ldexp(v, k) for v in X],
                    variance_bound=math.ldexp(bound, 2 * k),
                    delta=DELTA,
                )
                self.assertAlmostEqual(
                    math.ldexp(result.estimate, -k), unit.estimate, delta=1e-10
                )
                self.assertAlmostEqual(
                    math.ldexp(result.scale, k) / unit.scale, 1.0, delta=1e-12
                )

    def test_supplied_scale_divides_by_the_unit(self) -> None:
        """A scale ``a / c`` for data times ``c`` gives the same relative result."""
        unit = catoni_mean(X, scale=0.3)
        for k in (-997, -500, 0, 500, 997):
            with self.subTest(k=k):
                result = catoni_mean(
                    [math.ldexp(v, k) for v in X], scale=math.ldexp(0.3, -k)
                )
                self.assertAlmostEqual(
                    math.ldexp(result.estimate, -k), unit.estimate, delta=1e-10
                )

    def test_supplied_tolerance_is_in_data_units(self) -> None:
        """A tolerance given in data units is honoured at every scale."""
        for k in (-900, 0, 900):
            with self.subTest(k=k):
                result = catoni_mean(
                    [math.ldexp(v, k) for v in X],
                    scale=math.ldexp(0.3, -k),
                    tolerance=math.ldexp(1e-9, k),
                )
                self.assertAlmostEqual(
                    math.ldexp(result.estimate, -k),
                    bisect_root(0.3),
                    delta=2e-9,
                )

    def test_variance_bound_beyond_the_range_is_refused_by_name(self) -> None:
        """A plug-in bound above the largest double names itself in the refusal."""
        data = [math.ldexp(v, 600) for v in X]
        with self.assertRaisesRegex(ValueError, "variance bound exceeds the largest"):
            catoni_mean(data, delta=DELTA)
        result = catoni_mean(data, scale=math.ldexp(0.3, -600))
        self.assertAlmostEqual(
            math.ldexp(result.estimate, -600), bisect_root(0.3), delta=1e-10
        )

        """A supplied scale that is zero or infinite for these data is refused."""
        small = [math.ldexp(v, -100) for v in X]
        with self.assertRaisesRegex(ValueError, "scale leaves the double range"):
            catoni_mean(small, scale=5e-324)
        large = [math.ldexp(v, 900) for v in X]
        with self.assertRaisesRegex(ValueError, "scale leaves the double range"):
            catoni_mean(large, scale=1e300)

    def test_offset_costs_only_the_rounding_of_the_estimate(self) -> None:
        """At offsets up to ``2**40`` the estimate is the nearest double to the root."""
        theta = bisect_root(DEFAULT_SCALE)
        for offset in (0.0, 2.0**20, -(2.0**20), 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                data = [v + offset for v in X]
                result = catoni_mean(data, delta=DELTA)
                half_ulp = 0.5 * math.ulp(result.estimate) if offset else 0.0
                self.assertLessEqual(
                    abs(result.estimate - offset - theta), half_ulp + 1e-10
                )
                self.assertLess(abs(result.residual), 1e-9)

    def test_range_beyond_the_largest_double(self) -> None:
        """Data spanning more than the double range still give a finite estimate."""
        big = 0.9 * sys.float_info.max
        data = [-big, big, 0.5 * big, -0.5 * big, 0.25 * big]
        result = catoni_mean(data, scale=math.ldexp(1.0, -1020))
        self.assertTrue(math.isfinite(result.estimate))
        self.assertLess(abs(result.estimate), big)

    def test_constant_sample_is_unchanged(self) -> None:
        """Equal values give that value at any scale, with no iterations."""
        for k in (-1000, 0, 1000):
            with self.subTest(k=k):
                value = math.ldexp(0.3, k)
                result = catoni_mean([value] * 4)
                self.assertEqual(result.estimate, value)
                self.assertEqual(result.iterations, 0)


class MedianOfMeansScaleTests(unittest.TestCase):
    """Block means and their median are exact in scale."""

    def test_estimate_at_every_scale(self) -> None:
        """The median of the exact block means is reproduced at every scale."""
        blocks = 3
        sizes = (4, 4, 4)
        means, start = [], 0
        for size in sizes:
            means.append(sum(FRACTIONS[start : start + size]) / size)
            start += size
        want = float(sorted(means)[1])
        for k in (-1000, -500, 0, 500, 1000):
            with self.subTest(k=k):
                data = [math.ldexp(v, k) for v in X]
                result = median_of_means(data, blocks=blocks, assignment="sequential")
                self.assertAlmostEqual(
                    math.ldexp(result.estimate, -k), want, delta=1e-12
                )

    def test_even_block_count_near_the_top_of_the_range(self) -> None:
        """The mean of the two middle block means does not overflow."""
        top = 1.6e308
        data = [top] * 4 + [top + 1e307] * 4
        result = median_of_means(data, blocks=2, assignment="sequential")
        self.assertAlmostEqual(result.estimate / 1.65e308, 1.0, delta=1e-12)

    def test_block_sums_beyond_the_range_do_not_fail(self) -> None:
        """A block whose sum exceeds the largest double still has its mean."""
        top = 1.7e308
        result = median_of_means([top] * 6, blocks=2, assignment="sequential")
        self.assertAlmostEqual(result.estimate / top, 1.0, delta=1e-15)


if __name__ == "__main__":
    unittest.main()
