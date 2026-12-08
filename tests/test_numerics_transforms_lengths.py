"""Coefficient-level tests of the Fourier transforms at long lengths.

The lengths are prime (997, 4093), smooth (1000, 100000), powers of two
(1024, 4096, 16384, 65536) and one more than a power of two (1025, 16385).
Three kinds of evidence are used, none of which is a round trip:

- the exact sum of ``tests/fourier_reference.py``: every bin of the forward
  transforms for the four lengths near one thousand, and bins at the two
  ends, at the middle and at fractions of the length for their inverse
  transforms and for the longer lengths;
- closed forms that hold for every bin: an impulse transforms to the roots
  of unity, a constant to one non-zero bin, a sinusoid on a bin to two;
- ``numpy.fft`` for every bin, when NumPy is installed.

The budgets are those of ``tests/test_numerics_transforms.py``. In the
default tier the two longest lengths have the forward transforms at chosen
bins, the impulse at every bin and the forward comparison with NumPy;
``UNCERTIS_SLOW=1`` adds their inverse transforms, the forced methods and
the other closed forms, and every bin of the forced methods near one
thousand.

References:
    [EQ-NUM-FFT-001], [EQ-NUM-FFT-003], [EQ-NUM-FFT-005], [EQ-NUM-FFT-006],
    [REF-COOLEY-TUKEY-1965], [REF-BLUESTEIN-1970], [REF-HARRIS-ETAL-2020].

"""

from __future__ import annotations

import importlib.util
import math
import os
import random
import unittest
from fractions import Fraction

import fourier_reference as reference

from uncertis.numerics.transforms import fft, ifft, irfft, plan_fft, plan_rfft, rfft

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"

FULL_LENGTHS = (997, 1000, 1024, 1025)
LONG_LENGTHS = (4093, 4096, 16384, 16385)
LONGEST_LENGTHS = (65536, 100000)
ALL_LENGTHS = FULL_LENGTHS + LONG_LENGTHS + LONGEST_LENGTHS
# Closed forms other than the impulse run at the two longest lengths only in
# the slow tier: each costs one or two transforms of the whole length.
CLOSED_FORM_LENGTHS = ALL_LENGTHS if SLOW else FULL_LENGTHS + LONG_LENGTHS

EXPECTED_METHOD = {
    997: "bluestein",
    1000: "mixed_radix",
    1024: "mixed_radix",
    1025: "mixed_radix",
    4093: "bluestein",
    4096: "mixed_radix",
    16384: "mixed_radix",
    16385: "mixed_radix",
    65536: "mixed_radix",
    100000: "mixed_radix",
}


def chosen_bins(n: int, count: int) -> tuple[int, ...]:
    """Return ``count`` bins of a length-``n`` transform, ends and middle first."""
    wanted = (0, 1, n // 2, n - 1, n // 3, n // 2 + 1, 2, n // 2 - 1, n // 5, n - 2)
    rng = random.Random(n)
    extra = tuple(rng.randrange(n) for _ in range(max(count - len(wanted), 0)))
    return tuple(dict.fromkeys((wanted + extra)[:count]))


def forced_methods(n: int) -> tuple[str, ...]:
    """Return the methods other than the planner's choice to run at ``n``."""
    methods = ["mixed_radix", "bluestein"]
    if n & (n - 1) == 0:
        methods.append("radix2")
    if n in (997, 4093):
        # One odd-prime butterfly of the whole length: quadratic work.
        methods.remove("mixed_radix")
    return tuple(methods)


def complex_signal(n: int, seed: int) -> list[complex]:
    """Return ``n`` random complex samples in the unit square."""
    rng = random.Random(seed * 1000003 + n)
    return [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]


def real_signal(n: int, seed: int) -> list[float]:
    """Return ``n`` random real samples in ``[-1, 1]``."""
    rng = random.Random(seed * 1000003 + n)
    return [rng.uniform(-1, 1) for _ in range(n)]


def half_spectrum(n: int, seed: int) -> tuple[list[complex], list[complex]]:
    """Return a random half spectrum and its Hermitian extension to ``n`` bins."""
    half = n // 2 + 1
    spectrum = complex_signal(half, seed)
    spectrum[0] = complex(spectrum[0].real, 0.0)
    if n % 2 == 0:
        spectrum[-1] = complex(spectrum[-1].real, 0.0)
    full = spectrum + [spectrum[n - k].conjugate() for k in range(half, n)]
    return spectrum, full


class LongLengthTests(unittest.TestCase):
    """Coefficients at the long lengths against the exact sum."""

    def assert_forward(
        self, n: int, bins: tuple[int, ...], methods: tuple[str, ...]
    ) -> None:
        """Compare forward and inverse complex transforms with the exact sums."""
        x = complex_signal(n, seed=1)
        forward = reference.exact_dft(x, bins=bins)
        backward = reference.exact_dft(x, inverse=True, bins=bins)
        budget = reference.fast_budget_squared(x)
        for method in methods:
            got = fft(x, method=method)
            back = ifft(x, method=method)
            self.assertEqual(len(got), n)
            self.assertEqual(len(back), n)
            for k, exact, exact_back in zip(bins, forward, backward, strict=True):
                self.assertLessEqual(
                    reference.deviation(got[k], exact) ** 2, budget, (n, method, k)
                )
                scaled = (exact_back[0] / n, exact_back[1] / n)
                self.assertLessEqual(
                    reference.deviation(back[k], scaled) ** 2 * n * n,
                    budget,
                    (n, method, k),
                )

    def assert_real(
        self, n: int, bins: tuple[int, ...], methods: tuple[str, ...]
    ) -> None:
        """Compare real transforms and their inverses with the exact sums."""
        half = n // 2 + 1
        x = real_signal(n, seed=2)
        low = tuple(k for k in bins if k < half)
        forward = reference.exact_dft(x, bins=low)
        budget = reference.fast_budget_squared(x)
        spectrum, full = half_spectrum(n, seed=3)
        backward = reference.exact_dft(full, inverse=True, bins=bins)
        budget_back = reference.fast_budget_squared(full)
        for method in methods:
            got = rfft(x, method=method)
            self.assertEqual(len(got), half)
            self.assertEqual(got[0].imag, 0.0)
            if n % 2 == 0:
                self.assertEqual(got[-1].imag, 0.0)
            for k, exact in zip(low, forward, strict=True):
                self.assertLessEqual(
                    reference.deviation(got[k], exact) ** 2, budget, (n, method, k)
                )
            back = irfft(spectrum, n, method=method)
            self.assertEqual(len(back), n)
            for j, exact in zip(bins, backward, strict=True):
                self.assertLessEqual(
                    (Fraction(back[j]) * n - exact[0]) ** 2, budget_back, (n, method, j)
                )

    def test_the_planner_chooses_as_stated(self) -> None:
        """The kernel of each long length is the one the tests assume."""
        for n, method in EXPECTED_METHOD.items():
            self.assertEqual(plan_fft(n).method, method, n)
        self.assertEqual(plan_fft(1000).radices, (4, 2, 5, 5, 5))
        self.assertEqual(plan_fft(65536).radices, (4,) * 8)
        self.assertEqual(plan_fft(100000).radices, (4, 4, 2, 5, 5, 5, 5, 5))
        self.assertEqual(plan_rfft(100000).complex_length, 50000)
        self.assertEqual(plan_rfft(16385).complex_length, 16385)

    def test_every_bin_near_one_thousand(self) -> None:
        """Every bin of the four lengths near one thousand."""
        for n in FULL_LENGTHS:
            with self.subTest(n=n):
                x = complex_signal(n, seed=8)
                budget = reference.fast_budget_squared(x)
                got = fft(x)
                for k, exact in enumerate(reference.exact_dft(x)):
                    self.assertLessEqual(
                        reference.deviation(got[k], exact) ** 2, budget, (n, k)
                    )
                real = real_signal(n, seed=9)
                budget = reference.fast_budget_squared(real)
                half = rfft(real)
                exact_half = reference.exact_dft(real, bins=range(n // 2 + 1))
                self.assertEqual(len(half), len(exact_half))
                for k, exact in enumerate(exact_half):
                    self.assertLessEqual(
                        reference.deviation(half[k], exact) ** 2, budget, (n, k)
                    )
                # Inverse transforms and forced methods: every bin in the
                # slow tier, forty-eight chosen bins otherwise.
                bins = tuple(range(n)) if SLOW else chosen_bins(n, 48)
                self.assert_forward(n, bins, ("auto", *forced_methods(n)))
                self.assert_real(n, bins, ("auto", *forced_methods(n)))

    def test_the_direct_sum_near_one_thousand(self) -> None:
        """The direct sum of a prime and of a smooth length, at its own budget."""
        for n in (997, 1000):
            x = complex_signal(n, seed=4)
            bins = chosen_bins(n, 40)
            exact = reference.exact_dft(x, bins=bins)
            budget = reference.direct_budget(x)
            got = fft(x, method="direct")
            for k, target in zip(bins, exact, strict=True):
                self.assertLessEqual(reference.deviation(got[k], target), budget, k)

    def test_chosen_bins_of_the_long_lengths(self) -> None:
        """Bins at the ends, the middle and fractions of four long lengths."""
        for n in LONG_LENGTHS:
            with self.subTest(n=n):
                bins = chosen_bins(n, 12)
                self.assert_forward(n, bins, ("auto",))
                self.assert_real(n, bins, ("auto",))

    def test_chosen_bins_of_the_longest_lengths(self) -> None:
        """The forward transforms of the two longest lengths at chosen bins."""
        for n in LONGEST_LENGTHS:
            with self.subTest(n=n):
                bins = chosen_bins(n, 6)
                x = complex_signal(n, seed=1)
                exact = reference.exact_dft(x, bins=bins)
                budget = reference.fast_budget_squared(x)
                got = fft(x)
                for k, target in zip(bins, exact, strict=True):
                    self.assertLessEqual(
                        reference.deviation(got[k], target) ** 2, budget, (n, k)
                    )
                real = real_signal(n, seed=2)
                low = tuple(k for k in bins if k <= n // 2)
                exact = reference.exact_dft(real, bins=low)
                budget = reference.fast_budget_squared(real)
                half = rfft(real)
                self.assertEqual(len(half), n // 2 + 1)
                for k, target in zip(low, exact, strict=True):
                    self.assertLessEqual(
                        reference.deviation(half[k], target) ** 2, budget, (n, k)
                    )

    @unittest.skipUnless(SLOW, "slow tier")
    def test_forced_methods_and_inverses_of_the_longer_lengths(self) -> None:
        """Forced methods and inverse transforms from 4093 samples upwards."""
        for n in LONG_LENGTHS + LONGEST_LENGTHS:
            with self.subTest(n=n):
                bins = chosen_bins(n, 16)
                self.assert_forward(n, bins, ("auto", *forced_methods(n)))
                self.assert_real(n, bins, ("auto", *forced_methods(n)))


class ClosedFormTests(unittest.TestCase):
    """Identities that fix every bin without a computed reference."""

    def test_an_impulse_gives_the_roots_of_unity_at_every_bin(self) -> None:
        """An impulse at ``m`` transforms to ``exp(-2 pi i k m / N)`` for all k."""
        scale = 1 << reference.BITS
        for n in ALL_LENGTHS:
            position = n // 3 + 1
            table = reference.root_table(n)
            x = [0.0] * n
            x[position] = 1.0
            got = fft(x)
            # The reference root is rounded to binary64 for the comparison:
            # half a unit of roundoff on top of the budget of the transform.
            budget = float(reference.fast_budget_squared(x)) ** 0.5 + 2.0**-53
            worst = 0.0
            for k in range(n):
                real, imag = table[(k * position) % n]
                worst = max(
                    worst,
                    abs(got[k].real - real / scale),
                    abs(got[k].imag - imag / scale),
                )
            self.assertLessEqual(worst, budget, n)

    def test_a_constant_has_one_bin(self) -> None:
        """A constant ``c`` transforms to ``N c`` at bin 0 and to zero elsewhere."""
        value = complex(0.75, -1.5)
        for n in CLOSED_FORM_LENGTHS:
            x = [value] * n
            got = fft(x)
            budget = float(reference.fast_budget_squared(x)) ** 0.5
            self.assertLessEqual(abs(got[0].real - n * value.real), budget, n)
            self.assertLessEqual(abs(got[0].imag - n * value.imag), budget, n)
            rest = max(max(abs(v.real), abs(v.imag)) for v in got[1:])
            self.assertLessEqual(rest, budget, n)

    def test_a_sinusoid_on_a_bin_has_two_bins(self) -> None:
        """A cosine of ``f`` cycles has ``N / 2`` at bins ``f`` and ``N - f``."""
        for n in CLOSED_FORM_LENGTHS:
            cycles = n // 7 + 1
            x = [math.cos(2 * math.pi * ((cycles * j) % n) / n) for j in range(n)]
            got = rfft(x)
            full = fft(x)
            # Each sample is a rounded cosine: its error, at most one unit
            # in the last place, adds at most N 2^-52 to any coefficient.
            budget = float(reference.fast_budget_squared(x)) ** 0.5 + n * 2.0**-52
            self.assertLessEqual(abs(got[cycles] - n / 2), 2 * budget, n)
            self.assertLessEqual(abs(full[cycles] - n / 2), 2 * budget, n)
            self.assertLessEqual(abs(full[n - cycles] - n / 2), 2 * budget, n)
            rest = max(abs(v) for k, v in enumerate(got) if k != cycles)
            self.assertLessEqual(rest, 2 * budget, n)
            rest = max(
                abs(v) for k, v in enumerate(full) if k not in (cycles, n - cycles)
            )
            self.assertLessEqual(rest, 2 * budget, n)

    def test_mixed_frequencies_separate(self) -> None:
        """Three tones and a mean land in their own bins with their amplitudes."""
        for n in CLOSED_FORM_LENGTHS:
            first, second, third = 3, n // 4 + 1, n // 2 - 2
            x = [
                0.5
                + 2.0 * math.cos(2 * math.pi * ((first * j) % n) / n)
                - 1.0 * math.sin(2 * math.pi * ((second * j) % n) / n)
                + 0.25 * math.cos(2 * math.pi * ((third * j) % n) / n)
                for j in range(n)
            ]
            got = rfft(x)
            budget = float(reference.fast_budget_squared(x)) ** 0.5 + 4 * n * 2.0**-52
            expected = {
                0: complex(0.5 * n, 0.0),
                first: complex(n, 0.0),
                second: complex(0.0, 0.5 * n),
                third: complex(0.125 * n, 0.0),
            }
            for k, target in expected.items():
                self.assertLessEqual(abs(got[k] - target), 2 * budget, (n, k))
            rest = max(abs(v) for k, v in enumerate(got) if k not in expected)
            self.assertLessEqual(rest, 2 * budget, n)


@unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
class NumpyComparisonTests(unittest.TestCase):
    """Every bin of every long length against ``numpy.fft``."""

    def test_all_four_transforms_at_every_bin(self) -> None:
        """Both libraries compute the same sums to within two budgets."""
        import numpy

        for n in ALL_LENGTHS:
            with self.subTest(n=n):
                x = complex_signal(n, seed=5)
                budget = 2 * float(reference.fast_budget_squared(x)) ** 0.5
                theirs = numpy.fft.fft(numpy.array(x))
                ours = numpy.array(fft(x))
                self.assertLessEqual(float(numpy.max(numpy.abs(ours - theirs))), budget)
                real = real_signal(n, seed=6)
                budget = 2 * float(reference.fast_budget_squared(real)) ** 0.5
                theirs = numpy.fft.rfft(numpy.array(real))
                ours = numpy.array(rfft(real))
                self.assertEqual(ours.shape, theirs.shape)
                self.assertLessEqual(float(numpy.max(numpy.abs(ours - theirs))), budget)
                if n in LONGEST_LENGTHS and not SLOW:
                    continue
                budget = 2 * float(reference.fast_budget_squared(x)) ** 0.5
                theirs = numpy.fft.ifft(numpy.array(x))
                ours = numpy.array(ifft(x))
                self.assertLessEqual(
                    float(numpy.max(numpy.abs(ours - theirs))) * n, budget
                )
                spectrum, full = half_spectrum(n, seed=7)
                budget = 2 * float(reference.fast_budget_squared(full)) ** 0.5
                theirs = numpy.fft.irfft(numpy.array(spectrum), n)
                ours = numpy.array(irfft(spectrum, n))
                self.assertLessEqual(
                    float(numpy.max(numpy.abs(ours - theirs))) * n, budget
                )


if __name__ == "__main__":
    unittest.main()
