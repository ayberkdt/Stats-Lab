"""The consumers of the transforms take the fast kernels (ADR-0513).

Two consumers computed with ``N^2`` products what the transform package
computes with ``N log N``: the ``"auto"`` selector of
``measurement.signal`` at every length that is not a power of two, and the
product of ``SymmetricToeplitz``. These tests state what moved and what did
not:

- ``"auto"`` is the planned kernel of ``uncertis.numerics.transforms`` at
  every length, and is the radix-2 kernel, bit for bit as before, at a power
  of two;
- ``"direct"`` is still the defining sum and ``"fft"`` still refuses a
  length that is not a power of two, in the same words;
- the product of ``SymmetricToeplitz`` is the product of
  ``ToeplitzOperator``: the defining sum, bit for bit as before, at the
  small orders where that is cheaper, and the transform route above them.

No value that passes through a transform is pinned; results are compared
with exact rational references or with identities of the quantity computed.

References:
    [EQ-MEAS-SIG-001], [EQ-MEAS-COV-003], [EQ-NUM-FFT-007],
    [EQ-NUM-TOEP-001].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

import convolution_reference
import fourier_reference as reference

from uncertis.measurement.dynamics.timing_uncertainty import (
    periodic_shift,
    spectral_derivative,
)
from uncertis.measurement.inference.structured_covariance import SymmetricToeplitz
from uncertis.measurement.signal.signal import (
    dft,
    idft,
    parseval_residual,
    rfft,
    welch_psd,
)
from uncertis.numerics import transforms
from uncertis.numerics.transforms import ToeplitzOperator

AWKWARD = (3, 6, 12, 100, 127, 250, 997, 1000)


def reals(n: int, seed: int) -> list[float]:
    """Return ``n`` reals in ``(-1, 1)`` from a seeded generator."""
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


def complexes(n: int, seed: int) -> list[complex]:
    """Return ``n`` complex numbers in the unit square."""
    rng = random.Random(seed)
    return [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]


class AutoSelectorTests(unittest.TestCase):
    """``"auto"`` of ``measurement.signal`` at every length."""

    def test_auto_is_the_planned_kernel_at_every_length(self) -> None:
        """The wrappers return what the transform package returns by default."""
        for n in AWKWARD:
            x, r = complexes(n, n), reals(n, n + 1)
            self.assertNotEqual(transforms.plan_fft(n).method, "direct", n)
            self.assertEqual(dft(x), transforms.fft(x), n)
            self.assertEqual(idft(x), transforms.ifft(x), n)
            self.assertEqual(rfft(r), transforms.rfft(r), n)

    def test_auto_is_no_longer_the_defining_sum(self) -> None:
        """At a thousand samples the two routes differ in their last digits."""
        x = complexes(1000, 5)
        self.assertNotEqual(dft(x), dft(x, method="direct"))
        self.assertNotEqual(idft(x), idft(x, method="direct"))

    def test_a_power_of_two_keeps_the_radix_two_kernel(self) -> None:
        """Bit for bit what ``"fft"`` returns, as before."""
        for n in (1, 2, 8, 64, 1024):
            x, r = complexes(n, n), reals(n, n + 1)
            self.assertEqual(dft(x), transforms.fft(x, method="radix2"), n)
            self.assertEqual(dft(x), dft(x, method="fft"), n)
            self.assertEqual(idft(x), transforms.ifft(x, method="radix2"), n)
            self.assertEqual(rfft(r), transforms.rfft(r, method="radix2"), n)

    def test_the_other_selectors_are_unchanged(self) -> None:
        """``"direct"`` is the defining sum; ``"fft"`` refuses as it did."""
        for n in (3, 12, 100):
            x = complexes(n, n)
            self.assertEqual(
                dft(x, method="direct"), transforms.fft(x, method="direct"), n
            )
            self.assertEqual(
                idft(x, method="direct"), transforms.ifft(x, method="direct"), n
            )
            for function in (dft, idft):
                with self.assertRaises(ValueError) as caught:
                    function(x, method="fft")
                self.assertEqual(
                    str(caught.exception),
                    "the radix-2 FFT needs a power-of-two length",
                )

    def test_awkward_lengths_against_the_exact_sum(self) -> None:
        """Prime, smooth and odd composite lengths at chosen bins."""
        for n in (997, 1000, 1025):
            x = complexes(n, n)
            bins = sorted({0, 1, n // 2, n - 1, *random.Random(n).sample(range(n), 6)})
            budget = reference.fast_budget_squared(x)
            got, back = dft(x), idft(x)
            forward = reference.exact_dft(x, bins=bins)
            inverse = reference.exact_dft(x, inverse=True, bins=bins)
            for k, truth, other in zip(bins, forward, inverse, strict=True):
                self.assertLessEqual(
                    reference.deviation(got[k], truth) ** 2, budget, (n, k)
                )
                scaled = (other[0] / n, other[1] / n)
                self.assertLessEqual(
                    reference.deviation(back[k], scaled) ** 2 * n * n, budget, (n, k)
                )

    def test_the_half_spectrum_of_an_awkward_length(self) -> None:
        """``rfft`` against the exact sum, with exactly real ends."""
        for n in (6, 100, 250, 999, 1000):
            x = reals(n, n)
            got = rfft(x)
            self.assertEqual(len(got), n // 2 + 1)
            self.assertEqual(got[0].imag, 0.0)
            if n % 2 == 0:
                self.assertEqual(got[-1].imag, 0.0)
            bins = sorted({0, 1, n // 4, n // 2})
            budget = reference.fast_budget_squared(x)
            for k, truth in zip(bins, reference.exact_dft(x, bins=bins), strict=True):
                self.assertLessEqual(
                    reference.deviation(got[k], truth) ** 2, budget, (n, k)
                )

    def test_a_real_record_has_an_exactly_hermitian_spectrum(self) -> None:
        """Real ends and conjugate pairs, exactly, as the defining sum gave."""
        for n in (*AWKWARD, 99, 1001):
            x = reals(n, n)
            got = dft(x)
            self.assertEqual(len(got), n)
            self.assertEqual(got[0].imag, 0.0, n)
            if n % 2 == 0:
                self.assertEqual(got[n // 2].imag, 0.0, n)
            for k in range(1, n):
                self.assertEqual(got[k], got[n - k].conjugate(), (n, k))
            self.assertEqual(got[: n // 2 + 1], transforms.rfft(x), n)
            # A record given as complex numbers with zero imaginary parts is
            # the same record.
            self.assertEqual(dft([complex(value) for value in x]), got, n)

    def test_the_inverse_of_a_hermitian_spectrum_is_exactly_real(self) -> None:
        """No imaginary rounding is left where the defining sum left none."""
        for n in (*AWKWARD, 99, 1001):
            x = reals(n, 2 * n)
            spectrum = dft(x)
            back = idft(spectrum)
            self.assertTrue(all(value.imag == 0.0 for value in back), n)
            want = transforms.irfft(spectrum[: n // 2 + 1], n)
            self.assertEqual(tuple(value.real for value in back), want, n)
            gap = max(abs(a.real - b) for a, b in zip(back, x, strict=True))
            self.assertLess(gap, 1e-13, n)
        # One bin off the symmetry and the spectrum is a complex one again.
        spectrum = list(dft(reals(12, 1)))
        spectrum[5] += 1e-9j
        self.assertEqual(idft(spectrum), transforms.ifft(spectrum))
        self.assertTrue(any(value.imag != 0.0 for value in idft(spectrum)))

    def test_the_inverse_undoes_the_forward_transform(self) -> None:
        """A round trip returns the samples to rounding at every length."""
        for n in AWKWARD:
            x = complexes(n, 3 * n)
            back = idft(dft(x))
            self.assertLess(
                max(abs(a - b) for a, b in zip(back, x, strict=True)), 1e-13
            )


class SpectralConsumerTests(unittest.TestCase):
    """Estimators built on the wrappers, at lengths that are not powers of two."""

    def test_the_energy_identity_at_a_thousand_samples(self) -> None:
        """Parseval's residual vanishes to rounding."""
        for n in (250, 1000, 1001):
            self.assertLess(abs(parseval_residual(reals(n, n))), 1e-12, n)

    def test_a_sinusoid_is_found_in_its_bin(self) -> None:
        """One-segment Welch estimate of a tone with a whole number of cycles."""
        n, fs, cycles, amplitude = 1000, 200.0, 37, 3.0
        x = [
            amplitude * math.sin(2.0 * math.pi * cycles * k / n + 0.4) for k in range(n)
        ]
        density = welch_psd(x, fs)
        peak = max(range(len(density.density)), key=density.density.__getitem__)
        self.assertEqual(peak, cycles)
        self.assertAlmostEqual(density.frequencies[peak], cycles * fs / n, places=9)
        # The one-sided density integrates to the mean square, a^2 / 2.
        power = math.fsum(density.density) * fs / n
        self.assertAlmostEqual(power, amplitude * amplitude / 2.0, places=9)
        floor = max(value for k, value in enumerate(density.density) if k != peak)
        self.assertLess(floor, 1e-20 * density.density[peak])

    def test_the_spectral_derivative_of_a_sinusoid(self) -> None:
        """Odd and even lengths; rounding at the Nyquist bin is not content."""
        for n in (99, 250, 999, 1000):
            dt = 0.01
            omega = 2.0 * math.pi * 7 / (n * dt)
            x = [math.sin(omega * k * dt) for k in range(n)]
            got = spectral_derivative(x, dt)
            for k in (0, 1, n // 3, n - 1):
                want = omega * math.cos(omega * k * dt)
                self.assertAlmostEqual(got[k] / omega, want / omega, places=9, msg=n)
            # The shift is in sample spacings and moves the instants later.
            shifted = periodic_shift(x, 0.25)
            for k in (0, n // 2, n - 1):
                want = math.sin(omega * (k + 0.25) * dt)
                self.assertAlmostEqual(shifted[k], want, places=10, msg=n)

    def test_content_at_the_nyquist_bin_is_still_refused(self) -> None:
        """An alternating record of even length has no unique derivative."""
        x = [(-1.0) ** k for k in range(250)]
        with self.assertRaisesRegex(ValueError, "Nyquist"):
            spectral_derivative(x, 0.01)


class ToeplitzProductTests(unittest.TestCase):
    """The product of ``SymmetricToeplitz``."""

    def defining_sum(self, t, v) -> tuple[float, ...]:
        """Return ``T v`` as the sum that the class computed before."""
        n = len(t)
        return tuple(
            math.fsum(t[abs(i - j)] * v[j] for j in range(n)) for i in range(n)
        )

    def test_the_product_is_the_operator_product(self) -> None:
        """At every order the class returns what the operator returns."""
        for n in (1, 2, 30, 600, 2000):
            t = [0.9**j for j in range(n)]
            v = reals(n, n)
            operator = ToeplitzOperator(t)
            self.assertEqual(SymmetricToeplitz(t).apply(v), operator.matvec(v), n)
        self.assertEqual(ToeplitzOperator([0.9**j for j in range(2000)]).method, "fft")

    def test_small_orders_keep_the_defining_sum(self) -> None:
        """Bit for bit the previous result where the sum is the cheaper route."""
        for n in (1, 2, 3, 8, 16, 30):
            t = [2.0] + reals(n - 1, n)
            v = reals(n, n + 1)
            self.assertEqual(ToeplitzOperator(t).method, "direct", n)
            self.assertEqual(SymmetricToeplitz(t).apply(v), self.defining_sum(t, v), n)

    def test_large_orders_against_exact_rows(self) -> None:
        """The transform route within its threshold, at chosen rows."""
        for n in (600, 2000):
            t = [2.0] + reals(n - 1, n)
            v = reals(n, n + 1)
            got = SymmetricToeplitz(t).apply(v)
            generator = t[:0:-1] + t
            rows = sorted({0, 1, n // 2, n - 1, *random.Random(n).sample(range(n), 4)})
            exact = convolution_reference.exact_convolution(
                generator, v, [i + n - 1 for i in rows]
            )
            budget = convolution_reference.transform_budget_squared(generator, v, 4 * n)
            for i, truth in zip(rows, exact, strict=True):
                error = abs(Fraction(got[i]) - truth[0])
                self.assertLessEqual(error * error, budget, (n, i))

    def test_the_product_undoes_the_levinson_solve(self) -> None:
        """``T (T^-1 b) = b`` with the fast product and the direct solve."""
        n = 600
        covariance = SymmetricToeplitz([0.8**j for j in range(n)])
        b = reals(n, 9)
        back = covariance.apply(covariance.solve(b))
        self.assertLess(max(abs(p - q) for p, q in zip(back, b, strict=True)), 1e-11)

    def test_refusals_are_unchanged(self) -> None:
        """A vector of the wrong length or with a non-finite entry."""
        covariance = SymmetricToeplitz([1.0, 0.5, 0.25])
        with self.assertRaises(ValueError) as caught:
            covariance.apply([1.0, 2.0])
        self.assertEqual(str(caught.exception), "vector must have length 3")
        with self.assertRaises(ValueError) as caught:
            covariance.apply([1.0, 2.0, math.nan])
        self.assertEqual(str(caught.exception), "vector must be finite")

    def test_a_product_beyond_the_range_is_refused(self) -> None:
        """An entry that binary64 cannot hold raises instead of being infinite."""
        covariance = SymmetricToeplitz([1e200, 1e200])
        with self.assertRaises(OverflowError):
            covariance.apply([1e200, 1e200])


if __name__ == "__main__":
    unittest.main()
