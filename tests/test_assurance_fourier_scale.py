"""The transform of ``measurement.signal`` at the ends of the binary64 range.

A coefficient of ``dft`` or a sample of ``idft`` is either a finite number
within rounding of the defining sum or a refusal; it is never ``inf`` or
``nan`` for finite input. Three situations are covered:

* partial sums that overflow although every coefficient is representable,
* a coefficient that is itself too large for binary64,
* an inverse transform whose samples are representable although the sum
  before the division by ``N`` is not.

The expected values are exact: every signal used here has a transform that
is a sum of at most two equal or opposite terms, or it is compared with the
exact integer sum of ``tests/fourier_reference.py``. The existing selectors
keep their meaning: ``"fft"`` is the radix-2 transform and refuses a length
that is not a power of two, ``"direct"`` is the defining sum, ``"auto"``
takes the first for a power of two and the second otherwise.

References:
    [EQ-MEAS-SIG-001], [EQ-NUM-FFT-007], [REF-COOLEY-TUKEY-1965].

"""

from __future__ import annotations

import math
import random
import sys
import unittest

import fourier_reference as reference

from uncertis.measurement.signal.signal import dft, idft, parseval_residual, rfft

LARGEST = sys.float_info.max


def finite(values: tuple[complex, ...]) -> bool:
    """Return whether every component of every value is finite."""
    return all(math.isfinite(v.real) and math.isfinite(v.imag) for v in values)


class ExtremeScaleTests(unittest.TestCase):
    """No ``inf`` and no ``nan`` for finite input."""

    def test_a_representable_spectrum_with_overflowing_partial_sums(self) -> None:
        """An alternating signal near the top has one bin, ``N`` times a sample."""
        value = LARGEST / 4
        for method in ("auto", "fft", "direct"):
            got = dft([value, -value, value, -value], method=method)
            self.assertEqual(got, (0j, 0j, complex(4 * value), 0j), method)
        for method in ("auto", "direct"):
            # Three quarters of the largest number: the sum is representable.
            got = dft([value, value, value], method=method)
            self.assertTrue(finite(got), method)
            self.assertEqual(got[0], complex(3 * value), method)
            self.assertLessEqual(abs(got[1]), 4 * 2.0**-53 * 3 * value, method)

    def test_an_unrepresentable_coefficient_is_refused(self) -> None:
        """A coefficient beyond binary64 raises instead of becoming ``inf``."""
        for method in ("auto", "fft", "direct"):
            with self.assertRaises(OverflowError, msg=method):
                dft([1e308] * 4, method=method)
        with self.assertRaises(OverflowError):
            dft([1e308] * 3)
        with self.assertRaises(OverflowError):
            rfft([1e308] * 4)

    def test_the_inverse_of_a_large_spectrum_is_returned(self) -> None:
        """Samples that are representable are returned although the sum is not."""
        for method in ("auto", "fft", "direct"):
            got = idft([LARGEST, LARGEST], method=method)
            self.assertEqual(got[0], complex(LARGEST), method)
            self.assertEqual(abs(got[1]), 0.0, method)
        got = idft([LARGEST / 2] * 3)
        self.assertEqual(got[0], complex(LARGEST / 2))
        self.assertTrue(finite(got))

    def test_tiny_signals_keep_their_bits(self) -> None:
        """A subnormal constant transforms to ``N`` times itself, exactly."""
        tiny = 5e-324
        for method in ("auto", "fft", "direct"):
            got = dft([tiny] * 4, method=method)
            self.assertEqual(got, (complex(4 * tiny), 0j, 0j, 0j), method)
        self.assertEqual(rfft([tiny] * 4), (complex(4 * tiny), 0j, 0j))


class SelectorMeaningTests(unittest.TestCase):
    """The three selectors mean what they meant."""

    def test_messages_and_refusals_are_unchanged(self) -> None:
        """Empty, non-finite and wrongly selected input is refused as before."""
        with self.assertRaisesRegex(ValueError, "non-empty"):
            dft([])
        with self.assertRaisesRegex(ValueError, "finite"):
            dft([1.0, math.inf])
        with self.assertRaisesRegex(ValueError, "finite"):
            dft([1.0, math.nan])
        with self.assertRaisesRegex(ValueError, "'auto', 'direct' or 'fft'"):
            dft([1.0, 2.0], method="bluestein")
        with self.assertRaisesRegex(ValueError, "radix-2 FFT needs a power-of-two"):
            dft([1.0, 2.0, 3.0], method="fft")
        with self.assertRaisesRegex(ValueError, "radix-2 FFT needs a power-of-two"):
            idft([1.0, 2.0, 3.0], method="fft")
        with self.assertRaisesRegex(ValueError, "non-empty"):
            idft([])

    def test_the_wording_of_the_refusals_is_unchanged(self) -> None:
        """Each refusal has the words it had, also where they name ``x``."""
        cases = (
            (dft, [], ValueError, "x must be non-empty"),
            (dft, [1.0, math.nan], ValueError, "x must be finite"),
            (idft, [], ValueError, "x must be non-empty"),
            (idft, [math.nan], ValueError, "x must be finite"),
            (idft, [complex(1.0, math.inf)], ValueError, "x must be finite"),
            (rfft, [], ValueError, "x must be non-empty"),
            (rfft, [math.inf], ValueError, "x must be finite"),
            (rfft, ["a"], TypeError, "x must be a real number"),
        )
        for function, argument, kind, message in cases:
            with self.subTest(function=function.__name__, argument=argument):
                with self.assertRaises(kind) as caught:
                    function(argument)
                self.assertEqual(str(caught.exception), message)
        for function in (dft, idft):
            with self.assertRaises(ValueError) as caught:
                function([1.0], method="x")
            self.assertEqual(
                str(caught.exception), "method must be 'auto', 'direct' or 'fft'"
            )
            with self.assertRaises(ValueError) as caught:
                function([1.0, 2.0, 3.0], method="fft")
            self.assertEqual(
                str(caught.exception), "the radix-2 FFT needs a power-of-two length"
            )

    def test_every_selector_against_the_exact_sum(self) -> None:
        """Each selector returns the defining sum, forward and inverse."""
        rng = random.Random(3)
        for n in (1, 2, 3, 8, 12, 31, 64, 100):
            x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
            forward = reference.exact_dft(x)
            backward = reference.exact_dft(x, inverse=True)
            budget = reference.fast_budget_squared(x)
            methods = ("auto", "direct") + (("fft",) if n & (n - 1) == 0 else ())
            for method in methods:
                got = dft(x, method=method)
                back = idft(x, method=method)
                self.assertEqual(len(got), n)
                for k in range(n):
                    self.assertLessEqual(
                        reference.deviation(got[k], forward[k]) ** 2,
                        budget,
                        (n, method, k),
                    )
                    exact = (backward[k][0] / n, backward[k][1] / n)
                    self.assertLessEqual(
                        reference.deviation(back[k], exact) ** 2 * n * n,
                        budget,
                        (n, method, k),
                    )

    def test_the_half_spectrum_is_the_first_half(self) -> None:
        """``rfft`` returns bins ``0 .. N // 2`` with real ends."""
        rng = random.Random(4)
        for n in (1, 2, 5, 8, 9, 16, 30):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            exact = reference.exact_dft(x, bins=range(n // 2 + 1))
            budget = reference.fast_budget_squared(x)
            got = rfft(x)
            self.assertEqual(len(got), n // 2 + 1)
            self.assertEqual(got[0].imag, 0.0)
            if n % 2 == 0:
                self.assertEqual(got[-1].imag, 0.0)
            for k, target in enumerate(exact):
                self.assertLessEqual(
                    reference.deviation(got[k], target) ** 2, budget, (n, k)
                )

    def test_numbers_that_complex_accepts_are_still_accepted(self) -> None:
        """Integers, booleans and numeric strings convert as ``complex`` does."""
        self.assertEqual(dft([1, 0]), (complex(1), complex(1)))
        self.assertEqual(dft([True, False]), (complex(1), complex(1)))
        self.assertEqual(dft(["1", "0"]), (complex(1), complex(1)))  # type: ignore[list-item]

    def test_parseval_residual_still_vanishes(self) -> None:
        """The energy identity of the convention holds to rounding."""
        rng = random.Random(5)
        for n in (7, 16, 30):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            self.assertLess(abs(parseval_residual(x)), 1e-13)


if __name__ == "__main__":
    unittest.main()
