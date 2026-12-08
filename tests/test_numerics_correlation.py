"""Lag-level tests of the correlation and covariance sequences.

The references are the exact lagged sums of ``tests/convolution_reference.py``
(integer and rational arithmetic; no import of the code under test). The
orientation of the lag axis is tested with records whose delay is known, the
zero-padding rule of the transform route with the lags closest to the record
length, and each normalization against its definition evaluated exactly.

References:
    [EQ-NUM-CORR-001] to [EQ-NUM-CORR-003], [REF-PERCIVAL-WALDEN-1993],
    [REF-BROCKWELL-DAVIS-2016].

"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import unittest
from fractions import Fraction

import convolution_reference as reference

from uncertis.numerics.transforms import (
    CORRELATION_METHODS,
    CORRELATION_NORMALIZATIONS,
    autocorrelation,
    autocovariance,
    correlation_lags,
    correlation_method,
    cross_correlation,
    cross_covariance,
)
from uncertis.stats.timeseries import autocovariance as series_autocovariance

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"

LENGTHS = (1, 2, 3, 4, 5, 7, 16, 31, 32, 63, 64, 127, 128, 255, 256)
U = reference.UNIT_ROUNDOFF


def real_record(n: int, seed: int) -> list[float]:
    """Return ``n`` reals in ``(-1, 1)`` from a seeded generator."""
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


def complex_record(n: int, seed: int) -> list[complex]:
    """Return ``n`` complex numbers in the unit square from a seeded generator."""
    rng = random.Random(seed)
    return [complex(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)) for _ in range(n)]


def transform_size(m: int, n: int) -> int:
    """Return an upper bound of the padded length for two records."""
    return 2 * (m + n)


class LagTestCase(unittest.TestCase):
    """Assertions against the exact lagged sums."""

    def assert_lags(self, got, x, y, lags, method, label, divisor=None) -> None:
        """Compare a sequence with the exact sums, lag by lag."""
        self.assertEqual(len(got), len(lags), label)
        exact = reference.exact_correlation(x, y, lags)
        flipped = reference.conjugate_reversed(y)
        budget = reference.transform_budget_squared(
            x, y, transform_size(len(x), len(y))
        )
        for index, (value, truth, k) in enumerate(zip(got, exact, lags, strict=True)):
            scale = Fraction(1) if divisor is None else Fraction(1) / divisor[index]
            truth = (truth[0] * scale, truth[1] * scale)
            deviation = reference.deviation(value, truth)
            if method == "direct":
                limit = reference.direct_budget(x, flipped, k + len(y) - 1) * scale
                limit += 2 * U * (abs(truth[0]) + abs(truth[1]))
                self.assertLessEqual(deviation, limit, f"{label}: lag {k}")
            else:
                limit = budget * scale * scale * 4
                self.assertLessEqual(deviation * deviation, limit, f"{label}: lag {k}")


class CrossCorrelationTests(LagTestCase):
    """The raw sums and their lags."""

    def test_every_lag_real_and_complex(self) -> None:
        """Every lag real and complex."""
        for index, m in enumerate(LENGTHS):
            n = LENGTHS[(index * 5 + 2) % len(LENGTHS)]
            for make in (real_record, complex_record):
                x, y = make(m, 3 * m + n), make(n, m + 7 * n)
                lags = correlation_lags(m, n)
                self.assertEqual(lags, range(-(n - 1), m))
                for method in CORRELATION_METHODS:
                    got = cross_correlation(x, y, method=method)
                    kind = float if make is real_record else complex
                    self.assertTrue(all(type(value) is kind for value in got))
                    resolved = correlation_method(
                        m, n, real=make is real_record, method=method
                    )
                    self.assert_lags(got, x, y, lags, resolved, f"{method} {m}x{n}")

    def test_limited_lags(self) -> None:
        """Limited lags."""
        for m, n, limit in (
            (1, 1, 0),
            (9, 9, 3),
            (64, 40, 39),
            (40, 64, 39),
            (255, 256, 17),
        ):
            x, y = real_record(m, m), real_record(n, n + 9)
            lags = correlation_lags(m, n, max_lag=limit)
            self.assertEqual(lags, range(-limit, limit + 1))
            for method in CORRELATION_METHODS:
                got = cross_correlation(x, y, max_lag=limit, method=method)
                resolved = correlation_method(m, n, max_lag=limit, method=method)
                self.assert_lags(
                    got, x, y, lags, resolved, f"{method} {m}x{n} L={limit}"
                )

    def test_a_delayed_copy_peaks_at_the_positive_delay(self) -> None:
        """A delayed copy peaks at the positive delay."""
        y = real_record(120, 4)
        for delay in (0, 1, 5, 23):
            x = [0.0] * delay + y[: 120 - delay]
            for method in ("direct", "fft"):
                got = cross_correlation(x, y, max_lag=30, method=method)
                lags = correlation_lags(120, 120, max_lag=30)
                peak = lags[max(range(len(got)), key=got.__getitem__)]
                self.assertEqual(peak, delay, method)
                # ... and swapping the records moves the peak to the other side.
                swapped = cross_correlation(y, x, max_lag=30, method=method)
                peak = lags[max(range(len(swapped)), key=swapped.__getitem__)]
                self.assertEqual(peak, -delay, method)

    def test_single_impulses_give_the_lag_by_hand(self) -> None:
        """Single impulses give the lag by hand."""
        # x has its impulse at index 4, y at index 1: x[n + k] y[n] is 6 at k = 3.
        x = [0.0, 0.0, 0.0, 0.0, 2.0]
        y = [0.0, 3.0, 0.0]
        got = cross_correlation(x, y, method="direct")
        lags = correlation_lags(5, 3)
        self.assertEqual(dict(zip(lags, got, strict=True))[3], 6.0)
        self.assertEqual(sum(1 for value in got if value != 0.0), 1)

    def test_the_second_record_is_conjugated_not_the_first(self) -> None:
        """The second record is conjugated not the first."""
        x = [complex(0.0, 1.0)]
        y = [complex(2.0, 3.0)]
        # i * conj(2 + 3i) = i (2 - 3i) = 3 + 2i
        self.assertEqual(cross_correlation(x, y, method="direct"), (complex(3.0, 2.0),))

    def test_negative_lags_of_one_record_are_the_conjugates(self) -> None:
        """Negative lags of one record are the conjugates."""
        x = complex_record(33, 2)
        both = cross_correlation(x, x, method="direct")
        lags = correlation_lags(33, 33)
        by_lag = dict(zip(lags, both, strict=True))
        positive = autocorrelation(x, method="direct")
        for k in range(33):
            self.assertEqual(by_lag[k], positive[k])
            self.assertEqual(by_lag[-k], positive[k].conjugate())


class PaddingTests(LagTestCase):
    """The transform route at the lags a short padding would corrupt."""

    def test_autocorrelation_at_the_largest_lags(self) -> None:
        """Autocorrelation at the largest lags."""
        for n in (5, 16, 31, 64, 100, 255):
            x = real_record(n, n)
            for limit in (0, 1, n // 2, n - 2, n - 1):
                if limit < 0:
                    continue
                got = autocorrelation(x, max_lag=limit, method="fft")
                self.assert_lags(got, x, x, range(limit + 1), "fft", f"n={n} L={limit}")

    def test_a_constant_record_has_the_triangle(self) -> None:
        """A constant record has the triangle."""
        # r[k] = n - k for a record of ones; a padding shorter than n + k
        # would return n at every lag.
        for n in (4, 30, 64, 129):
            for method in ("direct", "fft"):
                got = autocorrelation([1.0] * n, method=method)
                for k, value in enumerate(got):
                    self.assertAlmostEqual(
                        value, n - k, places=10, msg=f"{method} {n} {k}"
                    )

    def test_cross_correlation_at_the_largest_lags(self) -> None:
        """Cross correlation at the largest lags."""
        for m, n in ((7, 7), (64, 64), (100, 37), (37, 100)):
            x, y = real_record(m, 1), real_record(n, 2)
            limit = min(m, n) - 1
            got = cross_correlation(x, y, max_lag=limit, method="fft")
            self.assert_lags(got, x, y, range(-limit, limit + 1), "fft", f"{m}x{n}")


class NormalizationTests(LagTestCase):
    """Each normalization against its definition."""

    def test_autocorrelation_normalizations(self) -> None:
        """Autocorrelation normalizations."""
        for n in (1, 2, 9, 64, 100):
            x = real_record(n, 5 * n)
            limit = n - 1
            lags = range(limit + 1)
            exact_zero = reference.exact_correlation(x, x, [0])[0][0]
            divisors = {
                "none": [Fraction(1)] * n,
                "biased": [Fraction(n)] * n,
                "unbiased": [Fraction(n - k) for k in lags],
                "coefficient": [exact_zero] * n,
            }
            for normalization in CORRELATION_NORMALIZATIONS:
                for method in ("direct", "fft"):
                    got = autocorrelation(x, normalization=normalization, method=method)
                    self.assert_lags(
                        got,
                        x,
                        x,
                        lags,
                        method,
                        f"{normalization} {method} n={n}",
                        divisors[normalization],
                    )

    def test_coefficient_is_one_at_lag_zero_and_bounded(self) -> None:
        """Coefficient is one at lag zero and bounded."""
        for make in (real_record, complex_record):
            x, y = make(80, 1), make(80, 2)
            for method in ("direct", "fft"):
                own = autocorrelation(x, normalization="coefficient", method=method)
                self.assertEqual(own[0], 1.0)
                self.assertTrue(all(abs(value) <= 1.0 + 1e-12 for value in own))
                cross = cross_correlation(
                    x, y, normalization="coefficient", method=method
                )
                self.assertTrue(all(abs(value) <= 1.0 + 1e-12 for value in cross))
        # Proportional records correlate with coefficient exactly one in modulus.
        x = real_record(40, 3)
        y = [-2.0 * value for value in x]
        centre = cross_correlation(x, y, max_lag=0, normalization="coefficient")
        self.assertAlmostEqual(centre[0], -1.0, places=14)

    def test_coefficient_does_not_depend_on_a_power_of_two_scale(self) -> None:
        """Coefficient does not depend on a power of two scale."""
        x, y = real_record(50, 1), real_record(50, 2)
        base = cross_correlation(x, y, normalization="coefficient", method="direct")
        for power in (-700, -40, 3, 500):
            scaled_x = [math.ldexp(value, power) for value in x]
            scaled_y = [math.ldexp(value, -power) for value in y]
            got = cross_correlation(
                scaled_x, scaled_y, normalization="coefficient", method="direct"
            )
            self.assertEqual(got, base, power)

    def test_unequal_lengths_are_refused_where_one_length_is_needed(self) -> None:
        """Unequal lengths are refused where one length is needed."""
        for normalization in ("biased", "unbiased"):
            with self.assertRaisesRegex(ValueError, "one length"):
                cross_correlation([1.0, 2.0], [1.0], normalization=normalization)
        with self.assertRaisesRegex(ValueError, "one length"):
            cross_covariance([1.0, 2.0], [1.0, 2.0, 3.0])
        # The raw sums and the coefficient are defined for any two lengths.
        self.assertEqual(len(cross_correlation([1.0, 2.0], [1.0])), 2)
        self.assertEqual(
            len(cross_correlation([1.0, 2.0], [1.0], normalization="coefficient")), 2
        )


class CovarianceTests(unittest.TestCase):
    """Mean removal and the statistical conventions."""

    def assert_centred(self, got, x, y, lags, divisor, places_factor, label) -> None:
        """Compare with exact sums about the exact means.

        The record is centred in floating point, so each centred sample has
        an absolute error of a few units in the last place of the largest
        sample; the budget carries that error through the lagged sum.
        """
        n = len(x)
        exact = reference.exact_centred_correlation(x, y, lags)
        peak = max(
            max(abs(complex(v).real), abs(complex(v).imag)) for v in list(x) + list(y)
        )
        spread = 2 * Fraction(peak)
        per_sample = 4 * U * Fraction(peak)
        budget = (
            places_factor * (U * n * spread * spread + 2 * n * per_sample * spread)
            + reference.SMALLEST_SUBNORMAL
        )
        for index, (value, truth) in enumerate(zip(got, exact, strict=True)):
            scale = Fraction(1) / divisor[index]
            deviation = reference.deviation(value, (truth[0] * scale, truth[1] * scale))
            self.assertLessEqual(deviation, budget * scale, f"{label}: item {index}")

    def test_autocovariance_about_the_exact_mean(self) -> None:
        """Autocovariance about the exact mean."""
        for n in (2, 3, 16, 63, 200):
            for make in (real_record, complex_record):
                x = [value + 5.0 for value in make(n, n + 1)]
                lags = range(n)
                for method in ("direct", "fft"):
                    factor = 4 if method == "direct" else 64
                    got = autocovariance(x, method=method)
                    self.assert_centred(
                        got,
                        x,
                        x,
                        lags,
                        [Fraction(n)] * n,
                        factor,
                        f"biased {method} {n}",
                    )
                    got = autocovariance(x, normalization="unbiased", method=method)
                    self.assert_centred(
                        got,
                        x,
                        x,
                        lags,
                        [Fraction(n - k) for k in lags],
                        factor,
                        f"unbiased {method} {n}",
                    )

    def test_cross_covariance_about_the_exact_means(self) -> None:
        """Cross covariance about the exact means."""
        for n in (2, 9, 64):
            x = [value - 3.0 for value in real_record(n, 1)]
            y = [value + 8.0 for value in real_record(n, 2)]
            lags = correlation_lags(n, n)
            for method in ("direct", "fft"):
                factor = 4 if method == "direct" else 64
                got = cross_covariance(x, y, method=method)
                self.assert_centred(
                    got, x, y, lags, [Fraction(n)] * len(lags), factor, f"{method} {n}"
                )

    def test_a_constant_shift_does_not_change_a_covariance(self) -> None:
        """A constant shift does not change a covariance."""
        x = [float(value) for value in (3, 1, 4, 1, 5, 9, 2, 6)]
        shifted = [value + 1024.0 for value in x]
        self.assertEqual(
            autocovariance(x, method="direct"), autocovariance(shifted, method="direct")
        )
        # ... but it changes an autocorrelation, which keeps the mean.
        self.assertNotEqual(
            autocorrelation(x, method="direct"),
            autocorrelation(shifted, method="direct"),
        )

    def test_the_default_is_the_sample_autocovariance_of_the_time_series_package(
        self,
    ) -> None:
        """The default is the sample autocovariance of the time series package."""
        for n, limit in ((10, 9), (200, 23), (500, 40)):
            rng = random.Random(n)
            x = [rng.gauss(2.0, 3.0) for _ in range(n)]
            got = autocovariance(x, max_lag=limit, method="direct")
            self.assertEqual(got, series_autocovariance(x, limit))

    def test_the_coefficient_is_the_autocorrelation_function(self) -> None:
        """The coefficient is the autocorrelation function."""
        x = [float(value) for value in (2, 4, 4, 4, 5, 5, 7, 9)]
        rho = autocovariance(x, normalization="coefficient", method="direct")
        gamma = autocovariance(x, method="direct")
        self.assertEqual(rho[0], 1.0)
        for k in range(8):
            self.assertAlmostEqual(rho[k], gamma[k] / gamma[0], places=15)
        # By hand: mean 5, deviations -3 -1 -1 -1 0 0 2 4; their squares sum
        # to 32 and the products of neighbours to 3 + 1 + 1 + 8 = 13.
        self.assertEqual(gamma[0], 4.0)
        self.assertEqual(gamma[1], 1.625)

    def test_a_constant_record(self) -> None:
        """A constant record."""
        self.assertEqual(autocovariance([2.5] * 6), (0.0,) * 6)
        with self.assertRaisesRegex(ValueError, "constant"):
            autocovariance([2.5] * 6, normalization="coefficient")
        with self.assertRaisesRegex(ValueError, "identically zero"):
            autocorrelation([0.0] * 6, normalization="coefficient")
        with self.assertRaisesRegex(ValueError, "identically zero"):
            cross_correlation([1.0, 2.0], [0.0, 0.0], normalization="coefficient")

    def test_the_biased_sequence_is_positive_semidefinite(self) -> None:
        """The biased sequence is positive semidefinite."""
        # sum_k c[|k|] exp(-i w k) = |sum_n (x_n - mean) exp(-i w n)|^2 / n >= 0
        x = real_record(24, 6)
        gamma = autocovariance(x, method="direct")
        for step in range(49):
            omega = math.pi * step / 48
            value = gamma[0] + 2.0 * math.fsum(
                gamma[k] * math.cos(omega * k) for k in range(1, 24)
            )
            self.assertGreater(value, -1e-13)
        unbiased = autocovariance(x, normalization="unbiased", method="direct")
        spectrum = [
            unbiased[0]
            + 2.0
            * math.fsum(
                unbiased[k] * math.cos(math.pi * s / 48 * k) for k in range(1, 24)
            )
            for s in range(49)
        ]
        self.assertLess(min(spectrum), -1e-3)


class ScaleTests(unittest.TestCase):
    """Records at the edges of the binary64 range."""

    def test_a_mean_square_is_returned_when_the_sum_of_squares_overflows(self) -> None:
        """A mean square is returned when the sum of squares overflows."""
        x = [1.3e154, 1.3e154]
        got = autocorrelation(x, normalization="biased")
        self.assertEqual(got[0], 1.3e154 * 1.3e154)
        self.assertTrue(all(math.isfinite(value) for value in got))
        with self.assertRaises(OverflowError):
            autocorrelation(x)

    def test_the_mean_of_huge_values_does_not_overflow(self) -> None:
        """The mean of huge values does not overflow."""
        x = [1.5e308, 1.7e308, 1.5e308, 1.7e308]
        rho = autocovariance(x, normalization="coefficient", method="direct")
        self.assertEqual(rho[0], 1.0)
        self.assertAlmostEqual(rho[1], -0.75, places=12)

    def test_tiny_records(self) -> None:
        """Tiny records."""
        x = [math.ldexp(value, -520) for value in (1.0, -2.0, 3.0, 0.5)]
        for method in ("direct", "fft"):
            rho = autocorrelation(x, normalization="coefficient", method=method)
            self.assertEqual(rho[0], 1.0)
            self.assertAlmostEqual(rho[1], (-2.0 - 6.0 + 1.5) / 14.25, places=13)
            raw = autocorrelation(x, method=method)
            self.assertAlmostEqual(math.ldexp(raw[0], 1040), 14.25, places=10)


class ValidationTests(unittest.TestCase):
    """Refusals."""

    def test_bad_records_and_options(self) -> None:
        """Bad records and options."""
        for bad in ([], "abc", None, 3.0):
            with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                autocorrelation(bad)
            with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                cross_correlation([1.0], bad)
        with self.assertRaisesRegex(ValueError, "x must be non-empty"):
            autocovariance([])
        with self.assertRaisesRegex(ValueError, "y must be non-empty"):
            cross_covariance([1.0], [])
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                autocorrelation([1.0, bad])
        with self.assertRaises(ValueError):
            autocorrelation([1.0, 2.0], normalization="scaled")
        with self.assertRaises(ValueError):
            autocorrelation([1.0, 2.0], method="overlap_add")
        with self.assertRaises(ValueError):
            autocorrelation([1.0, 2.0], backend="fftw")

    def test_max_lag(self) -> None:
        """Max lag."""
        with self.assertRaisesRegex(ValueError, "between 0 and 2"):
            autocorrelation([1.0, 2.0, 3.0], max_lag=3)
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            cross_correlation([1.0, 2.0, 3.0], [1.0, 2.0], max_lag=2)
        with self.assertRaises(ValueError):
            autocorrelation([1.0, 2.0, 3.0], max_lag=-1)
        for bad in (1.0, True, "1"):
            with self.assertRaises(TypeError):
                autocorrelation([1.0, 2.0, 3.0], max_lag=bad)
        self.assertEqual(correlation_lags(5), range(5))
        self.assertEqual(correlation_lags(5, max_lag=2), range(3))
        self.assertEqual(correlation_lags(5, 3), range(-2, 5))
        self.assertEqual(correlation_lags(5, 3, max_lag=2), range(-2, 3))
        with self.assertRaises(ValueError):
            correlation_lags(5, 3, max_lag=3)
        with self.assertRaises(TypeError):
            correlation_lags(5.0)

    def test_the_reported_route_is_the_one_that_runs(self) -> None:
        """The reported route is the one that runs."""
        self.assertEqual(correlation_method(40), "direct")
        self.assertEqual(correlation_method(100000), "fft")
        self.assertEqual(correlation_method(100000, max_lag=5), "direct")
        for n, limit in ((40, 39), (3000, 2999), (3000, 4)):
            x = real_record(n, n)
            route = correlation_method(n, max_lag=limit)
            self.assertEqual(
                autocorrelation(x, max_lag=limit),
                autocorrelation(x, max_lag=limit, method=route),
            )


@unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
class NumpyTests(unittest.TestCase):
    """An independent implementation of the same convention."""

    def test_numpy_correlate_has_the_same_lag_convention(self) -> None:
        """Numpy correlate has the same lag convention."""
        import numpy

        for m, n in ((5, 5), (40, 17), (17, 40), (300, 300)):
            for make in (real_record, complex_record):
                x, y = make(m, m), make(n, n + 3)
                want = numpy.correlate(x, y, "full")
                for method in CORRELATION_METHODS:
                    for backend in ("python", "numpy"):
                        got = cross_correlation(x, y, method=method, backend=backend)
                        worst = max(abs(g - w) for g, w in zip(got, want, strict=True))
                        self.assertLess(worst, 1e-12, (m, n, method, backend))


class LongRecordTests(LagTestCase):
    """Long records by the transform route, at chosen lags."""

    def test_long_autocorrelations(self) -> None:
        """Long autocorrelations."""
        lengths = (997, 1000, 1024, 1025, 4093, 4096, 16384, 16385)
        if SLOW:
            lengths += (65536, 100000)
        for n in lengths:
            x = real_record(n, n)
            self.assertEqual(correlation_method(n), "fft")
            got = autocorrelation(x, method="fft")
            self.assertEqual(len(got), n)
            rng = random.Random(n)
            lags = sorted(
                {0, 1, n // 2, n - 2, n - 1, *(rng.randrange(n) for _ in range(5))}
            )
            exact = reference.exact_correlation(x, x, lags)
            budget = reference.transform_budget_squared(x, x, 2 * n)
            for k, truth in zip(lags, exact, strict=True):
                deviation = reference.deviation(got[k], truth)
                self.assertLessEqual(
                    deviation * deviation, 4 * budget, f"n={n} lag {k}"
                )


if __name__ == "__main__":
    unittest.main()
