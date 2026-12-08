"""Coefficient-level tests of the general-length Fourier transforms.

Every expected coefficient comes from ``tests/fourier_reference.py``: the
defining sum in exact integer arithmetic with 256-bit roots of unity that are
built without the library and without a floating-point sine or cosine. A
round trip or an energy identity is never used as the evidence that a
coefficient is right; where one appears it is a consistency check and says
so.

Tolerances are stated as rounding-error budgets, exactly, in rationals:

- a fast kernel: ``4 u (ceil(log2 N) + 3) sqrt(N) ||x||_2`` per coefficient,
  with ``u = 2^-53``: the shape of the normwise bound known for the radix-2
  transform [REF-HIGHAM-2002], with a constant chosen here, so it is a test
  threshold and not a theorem;
- the direct reference: ``4 u sum_n (|Re x_n| + |Im x_n|)``, independent of
  ``N``, because ``math.fsum`` does not accumulate rounding
  [EQ-NUM-FFT-008].

References:
    [EQ-NUM-FFT-001], [EQ-NUM-FFT-002], [EQ-NUM-FFT-003], [EQ-NUM-FFT-004],
    [EQ-NUM-FFT-005], [EQ-NUM-FFT-006], [EQ-NUM-FFT-007], [EQ-NUM-FFT-008],
    [REF-COOLEY-TUKEY-1965], [REF-BLUESTEIN-1970], [REF-HIGHAM-2002].

"""

from __future__ import annotations

import importlib.util
import itertools
import math
import random
import sys
import unittest
from fractions import Fraction
from unittest import mock

import fourier_reference as reference

from uncertis.numerics.transforms import (
    METHODS,
    NORMS,
    RealTransformPlan,
    TransformPlan,
    _numpy_backend,
    clear_plan_cache,
    fft,
    ifft,
    irfft,
    plan_cache_info,
    plan_fft,
    plan_rfft,
    planning,
    rfft,
)
from uncertis.numerics.transforms._kernels import (
    BluesteinKernel,
    DirectKernel,
    MixedRadixKernel,
    RealEvenKernel,
    RealFullKernel,
)
from uncertis.numerics.transforms._roots import unit_root, unit_roots

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
HAVE_MPMATH = importlib.util.find_spec("mpmath") is not None

U = reference.UNIT_ROUNDOFF
SMALLEST = Fraction(5e-324)
SMALL_LENGTHS = (1, 2, 3, 4, 5, 7, 16, 31, 32, 63, 64, 127, 128, 255, 256)
FAST_METHODS = ("auto", "radix2", "mixed_radix", "bluestein")


def methods_for(n: int) -> tuple[str, ...]:
    """Return the fast methods that accept length ``n``."""
    return tuple(m for m in FAST_METHODS if m != "radix2" or n & (n - 1) == 0)


fast_budget_squared = reference.fast_budget_squared
direct_budget = reference.direct_budget


def signals(n: int, seed: int) -> dict[str, list[complex]]:
    """Return the input classes for length ``n``."""
    rng = random.Random(seed * 100003 + n)
    out: dict[str, list[complex]] = {
        "random complex": [
            complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)
        ],
        "random real": [complex(rng.uniform(-3, 3)) for _ in range(n)],
        "constant": [complex(0.3, -1.7)] * n,
        "impulse at 0": [complex(2.5, 0.5)] + [0j] * (n - 1),
        "impulse at the end": [0j] * (n - 1) + [complex(-1.25, 3.0)],
        "alternating": [complex((-1) ** j * 0.7) for j in range(n)],
        "wide range": [
            complex(rng.uniform(-1, 1) * 10.0 ** rng.randint(-12, 12)) for _ in range(n)
        ],
    }
    if n > 2:
        bin_one, bin_two = 1, n // 3 + 1
        out["sinusoid on a bin"] = [
            complex(math.cos(2 * math.pi * bin_two * j / n)) for j in range(n)
        ]
        out["mixed frequencies"] = [
            complex(
                1.0
                + 3.0 * math.cos(2 * math.pi * bin_one * j / n)
                - 0.5 * math.sin(2 * math.pi * bin_two * j / n),
                0.25 * math.cos(2 * math.pi * 0.37 * j),
            )
            for j in range(n)
        ]
        out["impulse inside"] = [0j] * n
        out["impulse inside"][n // 2] = complex(1.0, -1.0)
    return out


class ReferenceSelfTests(unittest.TestCase):
    """The reference is right before it is used to judge anything."""

    def test_roots_at_quarter_turns_are_the_known_values(self) -> None:
        """The reference roots at 0, 1/4, 1/2 and 3/4 of a turn are 1, -i, -1, i."""
        tolerance = reference.ROOT_ERROR
        for index, expected in ((0, (1, 0)), (1, (0, -1)), (2, (-1, 0)), (3, (0, 1))):
            real, imag = reference.exact_root(index, 4)
            self.assertLessEqual(abs(real - expected[0]), tolerance)
            self.assertLessEqual(abs(imag - expected[1]), tolerance)
        real, imag = reference.exact_root(1, 8)
        self.assertLessEqual(abs(real * real - Fraction(1, 2)), 4 * tolerance)
        self.assertLessEqual(abs(real + imag), 2 * tolerance)
        real, imag = reference.exact_root(1, 12)
        self.assertLessEqual(abs(imag + Fraction(1, 2)), tolerance)

    def test_roots_lie_on_the_circle_sum_to_zero_and_are_conjugate_symmetric(
        self,
    ) -> None:
        """Three identities of the roots hold far below binary64 rounding."""
        tolerance = reference.ROOT_ERROR
        for n in (2, 3, 5, 7, 31, 64, 255, 1000):
            roots = [reference.exact_root(j, n) for j in range(n)]
            for j, (real, imag) in enumerate(roots):
                self.assertLessEqual(abs(real * real + imag * imag - 1), 4 * tolerance)
                mirror = roots[(n - j) % n]
                self.assertLessEqual(abs(real - mirror[0]), 2 * tolerance)
                self.assertLessEqual(abs(imag + mirror[1]), 2 * tolerance)
            self.assertLessEqual(abs(sum(r for r, _ in roots)), n * tolerance)
            self.assertLessEqual(abs(sum(i for _, i in roots)), n * tolerance)

    def test_roots_multiply_as_powers(self) -> None:
        """A root of index j is the j-th power of the first root."""
        tolerance = reference.ROOT_ERROR
        n = 97
        for a, b in ((1, 1), (5, 40), (96, 96), (13, 84)):
            ar, ai = reference.exact_root(a, n)
            br, bi = reference.exact_root(b, n)
            cr, ci = reference.exact_root(a + b, n)
            self.assertLessEqual(abs(ar * br - ai * bi - cr), 4 * tolerance)
            self.assertLessEqual(abs(ar * bi + ai * br - ci), 4 * tolerance)

    def test_the_sum_of_a_two_point_signal_is_exact(self) -> None:
        """For N = 2 the roots are +1 and -1 and the reference is the exact sum."""
        got = reference.exact_dft([0.1, 0.2])
        self.assertEqual(got[0][0], Fraction(0.1) + Fraction(0.2))
        self.assertLessEqual(
            abs(got[1][0] - (Fraction(0.1) - Fraction(0.2))), reference.ROOT_ERROR
        )
        tiny = reference.exact_dft([1.0, 1e-300, -1.0, 1e-300])
        self.assertEqual(tiny[0], (2 * Fraction(1e-300), 0))

    def test_inverse_sign_is_the_conjugate_for_a_real_signal(self) -> None:
        """The inverse-sign sum of a real signal is the conjugate of the forward one."""
        x = [0.5, -1.25, 3.0, 0.125, 7.0]
        forward = reference.exact_dft(x)
        backward = reference.exact_dft(x, inverse=True)
        for (fr, fi), (br, bi) in zip(forward, backward, strict=True):
            self.assertLessEqual(abs(fr - br), 40 * reference.ROOT_ERROR)
            self.assertLessEqual(abs(fi + bi), 40 * reference.ROOT_ERROR)

    @unittest.skipUnless(HAVE_MPMATH, "mpmath is not installed")
    def test_roots_agree_with_mpmath(self) -> None:
        """An unrelated multiprecision library gives the same roots."""
        import mpmath

        with mpmath.workdps(90):
            for n in (1, 2, 3, 7, 12, 97, 1000):
                for j in range(n):
                    exact = mpmath.expjpi(mpmath.mpf(-2 * j) / n)
                    real, imag = reference.exact_root(j, n)
                    for mine, theirs in ((real, exact.real), (imag, exact.imag)):
                        gap = abs(
                            mpmath.mpf(mine.numerator) / mine.denominator - theirs
                        )
                        self.assertLess(gap, mpmath.mpf(2) ** -250)


class UnitRootTests(unittest.TestCase):
    """The roots of unity the kernels multiply by [EQ-NUM-FFT-002]."""

    def test_exact_values_and_symmetries(self) -> None:
        """Eighth-turn roots are exact; mirror images are bitwise mirrors."""
        self.assertEqual(unit_root(0, 5), complex(1.0, 0.0))
        self.assertEqual(
            [unit_root(j, 4) for j in range(4)], [1 + 0j, -1j, -1 + 0j, 1j]
        )
        eighth = unit_root(1, 8)
        self.assertEqual(eighth.real, -eighth.imag)
        self.assertEqual(eighth.real, math.sqrt(0.5))
        for n in (3, 8, 12, 97, 360, 1000, 1024):
            for j in range(1, n):
                self.assertEqual(unit_root(n - j, n), unit_root(j, n).conjugate())
            if n % 2 == 0:
                for j in range(n // 2):
                    self.assertEqual(unit_root(j + n // 2, n), -unit_root(j, n))
            if n % 4 == 0:
                for j in range(n // 4):
                    self.assertEqual(
                        unit_root(j + n // 4, n), unit_root(j, n) * complex(0, -1)
                    )

    def test_no_negative_zero_component(self) -> None:
        """No component of a root is a negative zero."""
        for n in (1, 2, 4, 8, 12):
            for j in range(n):
                root = unit_root(j, n)
                self.assertEqual(
                    math.copysign(1.0, root.real) * (root.real == 0.0), root.real == 0.0
                )
                self.assertEqual(
                    math.copysign(1.0, root.imag) * (root.imag == 0.0), root.imag == 0.0
                )

    def test_index_is_reduced_exactly(self) -> None:
        """An index beyond one turn gives the bits of its residue."""
        for n in (7, 8, 1000):
            for j in (n, n + 3, 5 * n + 1, -1, -n - 2, 10**30 + 1, -(10**25)):
                self.assertEqual(unit_root(j, n), unit_root(j % n, n))

    def test_sign_is_the_forward_one(self) -> None:
        """The first root has a negative imaginary part: exp(-2 pi i / N)."""
        # exp(-2 pi i / n) is in the lower half plane for n > 2.
        for n in (3, 5, 16, 1000):
            root = unit_root(1, n)
            self.assertLess(root.imag, 0.0)
            self.assertGreater(unit_root(n - 1, n).imag, 0.0)

    def test_each_component_is_within_three_units_of_roundoff(self) -> None:
        """Each component is within three units of roundoff of the exact root."""
        bound = 3 * U
        for n in (7, 12, 97, 360, 1000, 1024, 4096):
            for j in range(n):
                self.assertLessEqual(
                    reference.deviation(unit_root(j, n), reference.exact_root(j, n)),
                    bound + reference.ROOT_ERROR,
                    (n, j),
                )
        n = 100003
        for j in itertools.chain(range(0, n, 211), (1, n - 1, n // 8 + 1, n // 2)):
            self.assertLessEqual(
                reference.deviation(unit_root(j, n), reference.exact_root(j, n)),
                bound + reference.ROOT_ERROR,
                (n, j),
            )

    def test_table_steps(self) -> None:
        """A table with a step holds the roots of the stepped indices."""
        self.assertEqual(
            unit_roots(12, 5, step=5), [unit_root(5 * j, 12) for j in range(5)]
        )
        self.assertEqual(unit_roots(7, 0), [])


class CoefficientTests(unittest.TestCase):
    """Every coefficient against the exact sum, for every method."""

    def check(self, n: int, name: str, samples: list[complex], method: str) -> None:
        """Compare a forward and an inverse transform with the exact sums."""
        forward = reference.exact_dft(samples)
        backward = reference.exact_dft(samples, inverse=True)
        got = fft(samples, method=method)
        back = ifft(samples, method=method)
        self.assertEqual(len(got), n)
        self.assertEqual(len(back), n)
        if method == "direct":
            budget = direct_budget(samples)
            for k in range(n):
                self.assertLessEqual(
                    reference.deviation(got[k], forward[k]), budget, (n, name, k)
                )
                exact = (backward[k][0] / n, backward[k][1] / n)
                self.assertLessEqual(
                    reference.deviation(back[k], exact), budget, (n, name, k)
                )
            return
        budget_squared = fast_budget_squared(samples)
        for k in range(n):
            self.assertLessEqual(
                reference.deviation(got[k], forward[k]) ** 2,
                budget_squared,
                (n, name, method, k),
            )
            exact = (backward[k][0] / n, backward[k][1] / n)
            self.assertLessEqual(
                reference.deviation(back[k], exact) ** 2 * n * n,
                budget_squared,
                (n, name, method, k),
            )

    def test_fast_methods_on_every_input_class(self) -> None:
        """Every fast method, every input class and every small length, bin by bin."""
        for n in SMALL_LENGTHS:
            for name, samples in signals(n, seed=1).items():
                for method in methods_for(n):
                    with self.subTest(n=n, signal=name, method=method):
                        self.check(n, name, samples, method)

    def test_direct_reference_on_every_input_class(self) -> None:
        """The direct sum meets its own, tighter, budget on the same cases."""
        for n in SMALL_LENGTHS:
            for name, samples in signals(n, seed=2).items():
                with self.subTest(n=n, signal=name):
                    self.check(n, name, samples, "direct")

    def test_lengths_one_to_sixty(self) -> None:
        """Every length from 1 to 60 with the planner's own choice."""
        rng = random.Random(11)
        for n in range(1, 61):
            samples = [complex(rng.gauss(0, 1), rng.gauss(0, 1)) for _ in range(n)]
            for method in (*methods_for(n), "direct"):
                with self.subTest(n=n, method=method):
                    self.check(n, "gaussian", samples, method)

    def test_two_point_transform_is_one_rounding(self) -> None:
        """A two-point transform is one rounded sum and one rounded difference."""
        a, b = 0.1, 0.7
        for method in ("auto", "radix2", "mixed_radix", "direct"):
            got = fft([a, b], method=method)
            self.assertEqual(got, (complex(a + b), complex(a - b)), method)
        self.assertEqual(fft([complex(2.5, -1.0)]), (complex(2.5, -1.0),))
        self.assertEqual(ifft([complex(2.5, -1.0)]), (complex(2.5, -1.0),))

    def test_a_sinusoid_puts_its_energy_in_its_own_two_bins(self) -> None:
        """A cosine of frequency f has N/2 in bins f and N - f and nothing elsewhere."""
        # Independent of the reference: the bin index is the frequency.
        for n in (16, 31, 60, 127):
            for cycles in (1, 3, n // 2 - 1):
                x = [math.cos(2 * math.pi * cycles * j / n) for j in range(n)]
                for method in (*methods_for(n), "direct"):
                    spectrum = fft(x, method=method)
                    peaks = sorted(range(n), key=lambda k: -abs(spectrum[k]))[:2]
                    self.assertEqual(sorted(peaks), sorted((cycles, n - cycles)))
                    self.assertAlmostEqual(abs(spectrum[cycles]), n / 2, delta=1e-9)
                    others = max(
                        abs(v) for k, v in enumerate(spectrum) if k not in peaks
                    )
                    self.assertLess(others, 1e-9)

    def test_a_complex_exponential_has_one_bin_and_the_sign_is_minus(self) -> None:
        """exp(+2 pi i f n / N) lands in bin f, not in bin N - f."""
        # x_n = exp(+2 pi i f n / N) transforms to N at bin +f, not at N - f.
        for n in (8, 12, 21, 31):
            f = 2
            x = [
                complex(
                    math.cos(2 * math.pi * f * j / n), math.sin(2 * math.pi * f * j / n)
                )
                for j in range(n)
            ]
            for method in (*methods_for(n), "direct"):
                spectrum = fft(x, method=method)
                self.assertAlmostEqual(abs(spectrum[f] - n), 0.0, delta=1e-9)
                self.assertLess(abs(spectrum[n - f]), 1e-9)
                back = ifft(x, method=method)
                self.assertAlmostEqual(abs(back[n - f] - 1.0), 0.0, delta=1e-9)
                self.assertLess(abs(back[f]), 1e-9)

    def test_an_impulse_transforms_to_the_roots_of_unity(self) -> None:
        """An impulse at position m gives exp(-2 pi i k m / N)."""
        for n in (5, 16, 27, 31):
            for position in (1, n - 1, n // 2):
                x = [0.0] * n
                x[position] = 1.0
                for method in (*methods_for(n), "direct"):
                    spectrum = fft(x, method=method)
                    for k in range(n):
                        self.assertLessEqual(
                            reference.deviation(
                                spectrum[k], reference.exact_root(k * position, n)
                            ),
                            40 * U,
                            (n, position, method, k),
                        )


class NormalisationTests(unittest.TestCase):
    """The scale factor is where ``norm`` says, and nowhere else."""

    def test_each_convention_against_the_exact_sum(self) -> None:
        """Three conventions, both directions, against the scaled exact sum."""
        rng = random.Random(5)
        for n in (1, 2, 6, 9, 16, 31):
            x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
            forward = reference.exact_dft(x)
            backward = reference.exact_dft(x, inverse=True)
            root = math.sqrt(n)
            divisors = {
                "backward": (Fraction(1), Fraction(n)),
                "ortho": (Fraction(root), Fraction(root)),
                "forward": (Fraction(n), Fraction(1)),
            }
            self.assertEqual(set(divisors), set(NORMS))
            for norm, (down, up) in divisors.items():
                for method in (*methods_for(n), "direct"):
                    got = fft(x, method=method, norm=norm)
                    back = ifft(x, method=method, norm=norm)
                    budget = fast_budget_squared(x, factor=6)
                    for k in range(n):
                        exact = (forward[k][0] / down, forward[k][1] / down)
                        self.assertLessEqual(
                            reference.deviation(got[k], exact) ** 2 * down * down,
                            budget,
                            (n, norm, method, k),
                        )
                        exact = (backward[k][0] / up, backward[k][1] / up)
                        self.assertLessEqual(
                            reference.deviation(back[k], exact) ** 2 * up * up,
                            budget,
                            (n, norm, method, k),
                        )

    def test_power_of_two_scale_factors_are_exact(self) -> None:
        """Dividing by a power of two changes no significand bit."""
        x = [0.5, -0.25, 3.0, 1.0]
        plain = fft(x)
        self.assertEqual(fft(x, norm="forward"), tuple(v / 4 for v in plain))
        self.assertEqual(fft(x, norm="ortho"), tuple(v / 2 for v in plain))
        self.assertEqual(ifft(plain, norm="forward"), tuple(4 * v for v in ifft(plain)))

    def test_a_mismatched_pair_is_off_by_the_stated_factor(self) -> None:
        """An ortho forward call undone by a default inverse returns x / sqrt(N)."""
        x = [0.5, -0.25, 3.0, 1.0]
        back = ifft(fft(x, norm="ortho"))
        for got, value in zip(back, x, strict=True):
            self.assertAlmostEqual(got.real, value / 2, delta=1e-15)

    def test_real_transform_conventions(self) -> None:
        """The real transform applies the same three conventions."""
        rng = random.Random(6)
        for n in (2, 5, 8, 9):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            plain = rfft(x)
            for norm, divisor in (("ortho", math.sqrt(n)), ("forward", float(n))):
                got = rfft(x, norm=norm)
                for a, b in zip(got, plain, strict=True):
                    self.assertAlmostEqual(abs(a - b / divisor), 0.0, delta=1e-15)
                back = irfft(got, n, norm=norm)
                for a, b in zip(back, x, strict=True):
                    self.assertAlmostEqual(a, b, delta=1e-14)


class RealTransformTests(unittest.TestCase):
    """The half spectrum of a real signal and its inverse [EQ-NUM-FFT-006]."""

    def real_signals(self, n: int) -> dict[str, list[float]]:
        """Return the real input classes for length ``n``."""
        return {
            name: [value.real for value in samples]
            for name, samples in signals(n, seed=3).items()
        }

    def test_half_spectrum_against_the_exact_sum(self) -> None:
        """Every bin of the half spectrum against the exact sum, even and odd N."""
        for n in SMALL_LENGTHS:
            half = n // 2 + 1
            for name, x in self.real_signals(n).items():
                exact = reference.exact_dft(x, bins=range(half))
                budget = fast_budget_squared(x)
                for method in (*methods_for(n if n % 2 else n // 2), "direct"):
                    with self.subTest(n=n, signal=name, method=method):
                        got = rfft(x, method=method)
                        self.assertEqual(len(got), half)
                        for k in range(half):
                            self.assertLessEqual(
                                reference.deviation(got[k], exact[k]) ** 2,
                                budget,
                                (n, name, method, k),
                            )
                        self.assertEqual(got[0].imag, 0.0)
                        if n % 2 == 0:
                            self.assertEqual(got[-1].imag, 0.0)

    def test_inverse_against_the_exact_sum(self) -> None:
        """The inverse real transform against the exact Hermitian sum."""
        rng = random.Random(8)
        for n in SMALL_LENGTHS:
            half = n // 2 + 1
            spectrum = [
                complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(half)
            ]
            spectrum[0] = complex(spectrum[0].real, 0.0)
            if n % 2 == 0:
                spectrum[-1] = complex(spectrum[-1].real, 0.0)
            full = spectrum + [spectrum[n - k].conjugate() for k in range(half, n)]
            self.assertEqual(len(full), n)
            exact = reference.exact_dft(full, inverse=True)
            budget = fast_budget_squared(full)
            for method in (*methods_for(n if n % 2 else n // 2), "direct"):
                with self.subTest(n=n, method=method):
                    got = irfft(spectrum, n, method=method)
                    self.assertEqual(len(got), n)
                    for j in range(n):
                        self.assertIsInstance(got[j], float)
                        self.assertLessEqual(
                            abs(exact[j][1]), 8 * n * reference.ROOT_ERROR
                        )
                        self.assertLessEqual(
                            (Fraction(got[j]) * n - exact[j][0]) ** 2,
                            budget,
                            (n, method, j),
                        )

    def test_half_spectrum_is_the_first_half_of_the_complex_transform(self) -> None:
        """The half spectrum equals the first bins of the complex transform."""
        # A consistency check between two code paths, not a reference.
        rng = random.Random(9)
        for n in (2, 6, 9, 16, 30, 35, 64):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            full = fft(x)
            for a, b in zip(rfft(x), full, strict=False):
                self.assertAlmostEqual(abs(a - b), 0.0, delta=1e-13)
            for k in range(1, n):
                self.assertAlmostEqual(
                    abs(full[n - k] - full[k].conjugate()), 0.0, delta=1e-13
                )

    def test_energy_of_a_real_signal_from_its_half_spectrum(self) -> None:
        """Parseval with the interior bins counted twice and the Nyquist bin once."""
        # Consistency only: an energy identity cannot show a coefficient right.
        rng = random.Random(10)
        for n in (2, 7, 16, 31, 64):
            x = [rng.uniform(-1, 1) for _ in range(n)]
            spectrum = rfft(x)
            weights = [1.0] + [2.0] * (len(spectrum) - 1)
            if n % 2 == 0:
                weights[-1] = 1.0
            energy = sum(
                w * abs(v) ** 2 for w, v in zip(weights, spectrum, strict=True)
            )
            self.assertAlmostEqual(energy / n, sum(v * v for v in x), delta=1e-12)

    def test_length_is_an_argument_and_decides_the_signal(self) -> None:
        """Five bins give a signal of length 8 or of length 9, as asked."""
        spectrum = [complex(4.0), complex(1.0, -2.0), complex(0.5, 0.25), complex(-1.0)]
        even = irfft(spectrum, 6)
        self.assertEqual(len(even), 6)
        odd_spectrum = spectrum[:3] + [complex(-1.0, 0.75)]
        odd = irfft(odd_spectrum, 7)
        self.assertEqual(len(odd), 7)
        with self.assertRaises(ValueError):
            irfft(spectrum, 8)
        with self.assertRaises(ValueError):
            irfft(spectrum, 5)

    def test_refusals(self) -> None:
        """A wrong bin count and an imaginary bin 0 or Nyquist bin are refused."""
        with self.assertRaisesRegex(ValueError, "bin 0"):
            irfft([complex(1.0, 1e-300), complex(1.0, 2.0), complex(3.0)], 4)
        with self.assertRaisesRegex(ValueError, "bin N/2"):
            irfft([complex(1.0), complex(1.0, 2.0), complex(3.0, -1e-300)], 4)
        # An odd length has no bin N/2: the last bin may be complex.
        self.assertEqual(
            len(irfft([complex(1.0), complex(1.0, 2.0), complex(3.0, 1.0)], 5)), 5
        )
        with self.assertRaises(TypeError):
            rfft([1.0, complex(1.0, 0.0)])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            irfft([1.0, 2.0], 2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            irfft([1.0, 2.0], True)
        with self.assertRaises(ValueError):
            irfft([1.0], 0)
        with self.assertRaises(ValueError):
            irfft([], 1)
        with self.assertRaises(ValueError):
            rfft([])

    def test_plans_report_the_complex_length_that_runs(self) -> None:
        """An even real plan runs half the length, an odd one the full length."""
        self.assertEqual(plan_rfft(1000).complex_length, 500)
        self.assertEqual(plan_rfft(1001).complex_length, 1001)
        self.assertEqual(plan_rfft(2).complex_length, 1)
        even, complex_plan = plan_rfft(4096), plan_fft(4096)
        assert even.work is not None and complex_plan.work is not None
        # The model, not a timing: half the length underneath.
        self.assertLess(even.work, 0.75 * complex_plan.work)


class ScaleTests(unittest.TestCase):
    """Finite inputs over the whole binary64 range [EQ-NUM-FFT-007]."""

    def test_a_coefficient_beyond_binary64_is_refused(self) -> None:
        """An unrepresentable coefficient raises; inf and nan are never returned."""
        for method in (*FAST_METHODS, "direct"):
            with self.assertRaises(OverflowError):
                fft([1e308] * 4, method=method)
            with self.assertRaises(OverflowError):
                fft([1e308, -1e308, 1e308, -1e308], method=method)
        for method in ("auto", "mixed_radix", "bluestein", "direct"):
            with self.assertRaises(OverflowError):
                fft([1e308] * 3, method=method)
            with self.assertRaises(OverflowError):
                rfft([1e308] * 6, method=method)
        with self.assertRaises(OverflowError):
            ifft([1e308, 1e308], norm="forward")
        with self.assertRaises(OverflowError):
            irfft([1e308, 0.0, 1e308], 4, norm="forward")

    def test_representable_results_near_the_top_of_the_range(self) -> None:
        """Representable results are returned although partial sums would overflow."""
        top = sys.float_info.max
        self.assertEqual(ifft([top, top]), (complex(top, 0.0), 0j))
        self.assertEqual(fft([top / 4] * 4), (complex(top, 0.0), 0j, 0j, 0j))
        self.assertEqual(fft([1e308] * 4, norm="forward")[0], complex(1e308))
        self.assertEqual(irfft([top, 0.0, 0.0], 4), (top / 4,) * 4)
        rng = random.Random(21)
        for n in (3, 8, 12, 31):
            x = [
                complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) * 1e306
                for _ in range(n)
            ]
            exact = reference.exact_dft(x)
            budget = fast_budget_squared(x)
            for method in methods_for(n):
                got = fft(x, method=method, norm="forward")
                for k in range(n):
                    self.assertTrue(
                        math.isfinite(got[k].real) and math.isfinite(got[k].imag)
                    )
                    target = (exact[k][0] / n, exact[k][1] / n)
                    self.assertLessEqual(
                        reference.deviation(got[k], target) ** 2 * n * n, budget
                    )

    def test_subnormal_inputs(self) -> None:
        """Subnormal samples are transformed without losing them to underflow."""
        tiny = 5e-324
        ramp = [tiny * k for k in range(1, 9)]
        exact = reference.exact_dft(ramp)
        for method in (*FAST_METHODS, "direct"):
            got = fft(ramp, method=method)
            for k in range(8):
                self.assertLessEqual(
                    reference.deviation(got[k], exact[k]), SMALLEST, (method, k)
                )
        rng = random.Random(22)
        for n in (5, 9, 16):
            x = [rng.uniform(-1, 1) * 1e-310 for _ in range(n)]
            exact = reference.exact_dft(x)
            for method in methods_for(n):
                got = fft(x, method=method)
                for k in range(n):
                    self.assertLessEqual(
                        reference.deviation(got[k], exact[k]),
                        SMALLEST + 40 * U * reference.absolute_sum(x),
                    )

    def test_scaling_by_a_power_of_two_changes_nothing_but_the_exponent(self) -> None:
        """Scaling the input by a power of two scales every output bit for bit."""
        rng = random.Random(23)
        for n in (4, 7, 12, 31, 64):
            x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
            for method in (*methods_for(n), "direct"):
                plain = fft(x, method=method)
                back = ifft(x, method=method)
                for power in (950, -1000):
                    factor = math.ldexp(1.0, power)
                    scaled = [v * factor for v in x]
                    self.assertEqual(
                        fft(scaled, method=method),
                        tuple(v * factor for v in plain),
                        (n, method, power),
                    )
                    self.assertEqual(
                        ifft(scaled, method=method),
                        tuple(v * factor for v in back),
                        (n, method, power),
                    )
            real = [v.real for v in x]
            half = rfft(real)
            signal = irfft(half, n)
            for power in (950, -1000):
                factor = math.ldexp(1.0, power)
                self.assertEqual(
                    rfft([v * factor for v in real]), tuple(v * factor for v in half)
                )
                self.assertEqual(
                    irfft([v * factor for v in half], n),
                    tuple(v * factor for v in signal),
                )

    def test_the_direct_sum_keeps_what_cancellation_leaves(self) -> None:
        """The direct sum returns the small remainder of a large cancellation."""
        self.assertEqual(
            fft([1.0, 1e-300, -1.0, 1e-300], method="direct")[0], complex(2e-300)
        )
        self.assertEqual(fft([1e16, 1.0, -1e16, 1.0], method="direct")[0], complex(2.0))
        # Bin 2 of the same signal is 1e16 - 1 - 1e16 - 1: a running sum
        # returns -1, and so did the built-in sum before Python 3.12.
        self.assertEqual(
            fft([1e16, 1.0, -1e16, 1.0], method="direct")[2], complex(-2.0)
        )
        x = [1e16, 1.0, -1e16, 1.0, 3.0, -1e16, 1e16]
        exact = reference.exact_dft(x)
        got = fft(x, method="direct")
        for k in range(7):
            self.assertLessEqual(
                reference.deviation(got[k], exact[k]), direct_budget(x)
            )
        y = [
            complex(1e16, -1e16),
            complex(1.0, 1.0),
            complex(-1e16, 1e16),
            complex(1.0, 1.0),
        ]
        self.assertEqual(fft(y, method="direct")[0], complex(2.0, 2.0))

    def test_fast_kernels_stay_within_budget_under_cancellation(self) -> None:
        """Fast kernels meet the norm-relative budget when the sum cancels."""
        rng = random.Random(24)
        for n in (8, 15, 31, 64):
            base = [rng.uniform(-1, 1) for _ in range(n)]
            x = [1e12 + v for v in base]
            exact = reference.exact_dft(x)
            budget = fast_budget_squared(x)
            for method in methods_for(n):
                got = fft(x, method=method)
                for k in range(n):
                    self.assertLessEqual(
                        reference.deviation(got[k], exact[k]) ** 2,
                        budget,
                        (n, method, k),
                    )

    def test_zero_signal(self) -> None:
        """A zero signal transforms to positive zeros."""
        for method in (*FAST_METHODS, "direct"):
            self.assertEqual(fft([0.0] * 8, method=method), (0j,) * 8)
        self.assertEqual(irfft([0j] * 4, 7), (0.0,) * 7)


class ValidationTests(unittest.TestCase):
    """Malformed input is refused before any arithmetic."""

    def test_non_finite_and_empty_input(self) -> None:
        """nan, inf and an empty sequence are refused by all four functions."""
        for bad in (
            math.nan,
            math.inf,
            -math.inf,
            complex(1.0, math.nan),
            complex(math.inf, 0.0),
        ):
            with self.assertRaises(ValueError):
                fft([1.0, bad, 2.0])
            with self.assertRaises(ValueError):
                ifft([bad, 1.0])
            with self.assertRaises(ValueError):
                irfft([1.0, bad, 2.0], 4)
        for bad in (math.nan, math.inf):
            with self.assertRaises(ValueError):
                rfft([bad, 1.0, 2.0])
        with self.assertRaises(ValueError):
            fft([])
        with self.assertRaises(ValueError):
            ifft(())

    def test_wrong_types(self) -> None:
        """Strings, None, booleans and nested sequences are refused with TypeError."""
        for bad in ("1.0", None, [1.0], True):
            with self.assertRaises(TypeError):
                fft([1.0, bad])  # type: ignore[list-item]
            with self.assertRaises(TypeError):
                rfft([1.0, bad])  # type: ignore[list-item]
        with self.assertRaises(TypeError):
            fft(3.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_fft(8.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_fft(True)
        with self.assertRaises(TypeError):
            plan_rfft(8, repeats=2.0)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            plan_fft(8, repeats=True)

    def test_integers_and_fractions_are_numbers(self) -> None:
        """Integers and rationals are accepted as samples."""
        self.assertEqual(fft([1, 2, 3, 4]), fft([1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(rfft([1, Fraction(1, 2)]), rfft([1.0, 0.5]))

    def test_unknown_options(self) -> None:
        """An unknown method, norm, backend or accuracy is refused by name."""
        self.assertEqual(
            METHODS, ("auto", "direct", "radix2", "mixed_radix", "bluestein")
        )
        for call in (
            lambda: fft([1.0, 2.0], method="fft"),
            lambda: fft([1.0, 2.0], norm="unitary"),
            lambda: fft([1.0, 2.0], backend="scipy"),
            lambda: ifft([1.0, 2.0], method="rader"),
            lambda: rfft([1.0, 2.0], norm=None),  # type: ignore[arg-type]
            lambda: irfft([1.0, 2.0], 2, backend="fftw"),
            lambda: plan_fft(8, accuracy="exact"),
            lambda: plan_fft(0),
            lambda: plan_rfft(-4),
            lambda: plan_fft(8, repeats=0),
            lambda: plan_fft(8).fft([1.0] * 8, norm="none"),
            lambda: plan_rfft(8).irfft([1.0] * 5, norm="none"),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_radix_two_needs_a_power_of_two(self) -> None:
        """The radix-2 method refuses a length that is not a power of two."""
        for n in (3, 6, 12, 1000):
            with self.assertRaisesRegex(ValueError, "power-of-two"):
                fft([1.0] * n, method="radix2")
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            rfft([1.0] * 12, method="radix2")
        self.assertEqual(len(rfft([1.0] * 16, method="radix2")), 9)

    def test_a_plan_refuses_another_length(self) -> None:
        """A plan runs only the length it was built for."""
        plan = plan_fft(8)
        with self.assertRaisesRegex(ValueError, "length 8"):
            plan.fft([1.0] * 7)
        with self.assertRaisesRegex(ValueError, "length 8"):
            plan.ifft([1.0] * 9)
        real = plan_rfft(8)
        with self.assertRaises(ValueError):
            real.rfft([1.0] * 9)
        with self.assertRaisesRegex(ValueError, "length 5"):
            real.irfft([1.0] * 4)

    def test_reference_accuracy_is_the_direct_sum(self) -> None:
        """Reference accuracy selects the direct sum and refuses a fast method."""
        self.assertEqual(plan_fft(12, accuracy="reference").method, "direct")
        self.assertEqual(
            plan_fft(12, method="direct", accuracy="reference").method, "direct"
        )
        with self.assertRaises(ValueError):
            plan_fft(16, method="radix2", accuracy="reference")
        with self.assertRaises(ValueError):
            plan_rfft(16, method="bluestein", accuracy="reference")


class PlanTests(unittest.TestCase):
    """What a plan chooses and what it keeps [EQ-NUM-FFT-009]."""

    def test_factorization(self) -> None:
        """Prime factors and the order of the stage radices."""
        cases = {
            1: (),
            2: (2,),
            12: (2, 2, 3),
            97: (97,),
            1000: (2, 2, 2, 5, 5, 5),
            1025: (5, 5, 41),
            65536: (2,) * 16,
            100000: (2,) * 5 + (5,) * 5,
            16385: (5, 29, 113),
            9409: (97, 97),
        }
        for n, factors in cases.items():
            self.assertEqual(planning.prime_factors(n), factors)
            self.assertEqual(math.prod(planning._stage_radices(n)), n)
        self.assertEqual(planning._stage_radices(32), (4, 4, 2))
        self.assertEqual(planning._stage_radices(360), (4, 2, 3, 3, 5))

    def test_selection(self) -> None:
        """The kernel the planner chooses for smooth, prime and nearly prime lengths."""
        self.assertEqual(plan_fft(1).method, "mixed_radix")
        self.assertEqual(plan_fft(64).radices, (4, 4, 4))
        self.assertEqual(plan_fft(64, method="radix2").radices, (2,) * 6)
        self.assertEqual(plan_fft(1000).method, "mixed_radix")
        self.assertEqual(plan_fft(1025).radices, (5, 5, 41))
        for n in (127, 997, 4093, 2 * 997):
            plan = plan_fft(n)
            self.assertEqual(plan.method, "bluestein", n)
            assert plan.convolution_length is not None
            self.assertGreaterEqual(plan.convolution_length, 2 * n - 1)
            self.assertEqual(plan.radices, ())
        self.assertEqual(plan_fft(97 * 97).method, "mixed_radix")
        self.assertEqual(plan_fft(997, method="mixed_radix").radices, (997,))
        self.assertIsNone(plan_fft(64).convolution_length)
        self.assertEqual(plan_fft(8, method="direct").method, "direct")

    def test_convolution_length_is_never_too_short(self) -> None:
        """The convolution length is 5-smooth and at least 2 N - 1."""
        for n in range(1, 400):
            size = planning._convolution_length(n)
            self.assertGreaterEqual(size, 2 * n - 1, n)
            self.assertTrue(
                all(p in (2, 3, 5) for p in planning.prime_factors(size)), n
            )
        self.assertEqual(planning._convolution_length(3), 8)
        self.assertEqual(planning._convolution_length(79), 160)
        self.assertEqual(planning._smooth_length(1), 1)
        self.assertEqual(planning._smooth_length(7), 8)
        self.assertEqual(planning._smooth_length(11), 12)
        self.assertEqual(planning._smooth_length(26), 27)
        self.assertEqual(planning._smooth_length(121), 125)
        self.assertEqual(planning._smooth_length(1025), 1080)

    def test_repeats_spread_the_cost_of_building_the_kernel(self) -> None:
        """The one-off cost can tip a single transform, never a long run."""
        # Somewhere the one-off cost tips the choice; with many repeats it does not.
        tipped = [
            n
            for n in range(3, 400)
            if plan_fft(n, repeats=1).method != plan_fft(n, repeats=10**6).method
        ]
        self.assertTrue(tipped)
        for n in tipped:
            self.assertEqual(plan_fft(n, repeats=1).method, "mixed_radix")
            self.assertEqual(plan_fft(n, repeats=10**6).method, "bluestein")

    def test_a_plan_gives_what_the_function_gives(self) -> None:
        """A plan and the function-style call return identical tuples."""
        rng = random.Random(31)
        for n in (9, 16, 31, 100):
            x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
            plan = plan_fft(n)
            self.assertIsInstance(plan, TransformPlan)
            self.assertEqual(plan.fft(x), fft(x))
            self.assertEqual(plan.fft(x), plan.fft(x))
            self.assertEqual(plan.ifft(x, norm="ortho"), ifft(x, norm="ortho"))
            real_plan = plan_rfft(n)
            self.assertIsInstance(real_plan, RealTransformPlan)
            real = [v.real for v in x]
            self.assertEqual(real_plan.rfft(real), rfft(real))
            self.assertEqual(real_plan.irfft(rfft(real)), irfft(rfft(real), n))

    def test_input_is_not_modified(self) -> None:
        """No argument is modified in place."""
        x = [complex(k, -k) for k in range(12)]
        copy = list(x)
        fft(x)
        ifft(x)
        self.assertEqual(x, copy)
        real = [float(k) for k in range(12)]
        copy_real = list(real)
        half = list(rfft(real))
        copy_half = list(half)
        irfft(half, 12)
        self.assertEqual(real, copy_real)
        self.assertEqual(half, copy_half)

    def test_the_cache_is_bounded_in_count_and_in_size(self) -> None:
        """The plan cache never exceeds its two bounds and returns the kept plan."""
        clear_plan_cache()
        self.assertEqual(plan_cache_info().plans, 0)
        for n in range(2, 60):
            fft([1.0] * n)
            rfft([1.0] * n)
            info = plan_cache_info()
            self.assertLessEqual(info.plans, info.max_plans)
            self.assertLessEqual(info.table_entries, info.max_table_entries)
        self.assertEqual(plan_cache_info().plans, plan_cache_info().max_plans)
        clear_plan_cache()
        self.assertEqual(plan_cache_info().table_entries, 0)
        fft([1.0] * 8)
        first = planning.cached_plan(8, "auto", "python")
        self.assertIs(planning.cached_plan(8, "auto", "python"), first)
        self.assertIsNot(planning.cached_real_plan(8, "auto", "python"), first)

    def test_cache_eviction_order_and_oversized_plans(self) -> None:
        """The least recently used plan leaves first; an oversized plan is not kept."""
        cache = planning._PlanCache(max_plans=2, max_entries=100)
        plans = {n: plan_fft(n) for n in (4, 8, 16, 64)}
        self.assertEqual([plans[n].table_entries for n in (4, 8, 16)], [7, 15, 31])
        cache.put(("complex", 4, "auto", "python"), plans[4])
        cache.put(("complex", 8, "auto", "python"), plans[8])
        self.assertIs(cache.get(("complex", 4, "auto", "python")), plans[4])
        cache.put(("complex", 16, "auto", "python"), plans[16])
        # 8 was the least recently used one.
        self.assertIsNone(cache.get(("complex", 8, "auto", "python")))
        self.assertIs(cache.get(("complex", 4, "auto", "python")), plans[4])
        self.assertEqual(cache.info().table_entries, 7 + 31)
        self.assertGreater(plans[64].table_entries, 100)
        cache.put(("complex", 64, "auto", "python"), plans[64])
        self.assertIsNone(cache.get(("complex", 64, "auto", "python")))
        self.assertEqual(cache.info().plans, 2)
        cache.put(("complex", 4, "auto", "python"), plans[4])
        self.assertEqual(cache.info().table_entries, 7 + 31)
        tight = planning._PlanCache(max_plans=8, max_entries=40)
        tight.put(("complex", 8, "auto", "python"), plans[8])
        tight.put(("complex", 16, "auto", "python"), plans[16])
        self.assertEqual(tight.info().plans, 1)
        self.assertEqual(tight.info().table_entries, 31)


class KernelTests(unittest.TestCase):
    """The kernels by themselves, with radices and lengths chosen here."""

    def assert_kernel(self, kernel: object, n: int, seed: int) -> None:
        """Compare a kernel's output with the exact sum."""
        rng = random.Random(seed)
        x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
        exact = reference.exact_dft(x)
        got = kernel.run(list(x))  # type: ignore[attr-defined]
        budget = fast_budget_squared(x)
        self.assertEqual(len(got), n)
        for k in range(n):
            self.assertLessEqual(reference.deviation(got[k], exact[k]) ** 2, budget, k)

    def test_every_order_of_the_radices(self) -> None:
        """Every permutation of a set of radices gives the same sums."""
        for radices in (
            (2, 3, 5),
            (4, 2, 3),
            (3, 3, 4),
            (7, 2, 2),
            (5, 4, 7),
            (2, 2, 2, 3),
        ):
            n = math.prod(radices)
            for order in set(itertools.permutations(radices)):
                with self.subTest(order=order):
                    self.assert_kernel(MixedRadixKernel(n, order), n, seed=n)

    def test_radix_four_and_radix_two_agree_with_the_sum(self) -> None:
        """Radix-4 and radix-2 stages in several arrangements."""
        for radices in ((4,), (4, 4), (2, 4), (4, 2), (2, 2), (4, 4, 4, 2), (2,) * 9):
            n = math.prod(radices)
            self.assert_kernel(MixedRadixKernel(n, radices), n, seed=n + 1)

    def test_odd_primes_with_tabulated_and_with_generated_rows(self) -> None:
        """Odd-prime butterflies below and above the row-table limit."""
        for radices in (
            (3,),
            (5,),
            (7,),
            (11,),
            (13, 3),
            (61,),
            (67,),
            (3, 71),
            (127,),
            (131,),
            (2, 137, 2),
        ):
            n = math.prod(radices)
            self.assert_kernel(MixedRadixKernel(n, radices), n, seed=n + 2)

    def test_both_stage_orders_are_exercised_and_agree(self) -> None:
        """The two execution orders of a stage give the same coefficients."""
        # (8, 2): the first stage runs across the blocks, the last within one.
        n = 4096
        rng = random.Random(41)
        x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
        by_four = MixedRadixKernel(n, (4,) * 6).run(list(x))
        by_two = MixedRadixKernel(n, (2,) * 12).run(list(x))
        mixed = MixedRadixKernel(n, (2, 4, 2, 4, 4, 2, 2, 2, 2)).run(list(x))
        scale = math.sqrt(n * sum(abs(v) ** 2 for v in x))
        for a, b, c in zip(by_four, by_two, mixed, strict=True):
            self.assertLess(abs(a - b), 1e-14 * scale)
            self.assertLess(abs(a - c), 1e-14 * scale)
        exact = reference.exact_dft(x, bins=(0, 1, 2, 1000, 2047, 2048, 2049, 4095))
        budget = fast_budget_squared(x)
        for k, target in zip(
            (0, 1, 2, 1000, 2047, 2048, 2049, 4095), exact, strict=True
        ):
            self.assertLessEqual(reference.deviation(by_four[k], target) ** 2, budget)
            self.assertLessEqual(reference.deviation(by_two[k], target) ** 2, budget)
            self.assertLessEqual(reference.deviation(mixed[k], target) ** 2, budget)

    def test_invalid_radices(self) -> None:
        """A wrong product, a composite radix and radix 8 are refused."""
        with self.assertRaises(ValueError):
            MixedRadixKernel(12, (2, 2, 2))
        with self.assertRaises(ValueError):
            MixedRadixKernel(12, (2, 6))
        with self.assertRaises(ValueError):
            MixedRadixKernel(8, (8,))
        with self.assertRaises(ValueError):
            MixedRadixKernel(1, (1,))
        self.assertEqual(
            MixedRadixKernel(1, ()).run([complex(3.0, 4.0)]), [complex(3.0, 4.0)]
        )

    def test_bluestein_with_minimal_and_with_larger_convolutions(self) -> None:
        """The chirp transform with the shortest and with longer convolutions."""
        for n in (1, 2, 3, 5, 7, 16, 31, 100):
            for size in {2 * n - 1, 2 * n, 2 * n + 3, 4 * n}:
                if size < 1:
                    continue
                inner = MixedRadixKernel(size, planning._stage_radices(size))
                with self.subTest(n=n, size=size):
                    kernel = BluesteinKernel(n, inner)
                    self.assertEqual(kernel.convolution_length, size)
                    self.assert_kernel(kernel, n, seed=size)

    def test_bluestein_refuses_a_convolution_that_would_alias(self) -> None:
        """A convolution shorter than 2 N - 1 is refused."""
        for n in (2, 3, 5, 31):
            size = 2 * n - 2
            inner = MixedRadixKernel(size, planning._stage_radices(size))
            with self.assertRaises(ValueError):
                BluesteinKernel(n, inner)

    def test_direct_kernel_and_real_kernels(self) -> None:
        """The direct kernel and the two real kernels against the exact sum."""
        self.assert_kernel(DirectKernel(13), 13, seed=1)
        self.assertEqual(DirectKernel(13).table_entries(), 26)
        with self.assertRaises(ValueError):
            RealEvenKernel(7, MixedRadixKernel(3, (3,)))
        with self.assertRaises(ValueError):
            RealEvenKernel(8, MixedRadixKernel(3, (3,)))
        with self.assertRaises(ValueError):
            RealFullKernel(MixedRadixKernel(4, (4,)))
        self.assertEqual(RealFullKernel(MixedRadixKernel(9, (3, 3))).length, 9)

    def test_table_sizes_are_counted(self) -> None:
        """The reported table sizes are the stored tables."""
        self.assertEqual(MixedRadixKernel(8, (2, 2, 2)).table_entries(), 8 + 1 + 2 + 4)
        self.assertEqual(MixedRadixKernel(4, (4,)).table_entries(), 4 + 3)
        three = MixedRadixKernel(3, (3,))
        self.assertEqual(three.table_entries(), 3 + 2 + 3 + 2)
        # 67: 33 tabulated rows of 33 cosines and 33 sines; 131: rows not kept.
        tabulated = MixedRadixKernel(67, (67,))
        self.assertEqual(tabulated.table_entries(), 67 + 66 + 67 + 33 * 66)
        generated = MixedRadixKernel(131, (131,))
        self.assertEqual(generated.table_entries(), 131 + 130 + 131)
        self.assertEqual(
            plan_fft(997).table_entries, 997 + 2048 + plan_fft(2048).table_entries
        )
        self.assertEqual(plan_rfft(16).table_entries, 16 + plan_fft(8).table_entries)


@unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
class NumpyBackendTests(unittest.TestCase):
    """The optional backend computes the same sums."""

    def test_against_the_exact_sum(self) -> None:
        """The NumPy backend against the exact sum, all four transforms."""
        rng = random.Random(51)
        for n in (1, 2, 3, 8, 12, 31, 64, 100, 127):
            x = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(n)]
            forward = reference.exact_dft(x)
            backward = reference.exact_dft(x, inverse=True)
            budget = fast_budget_squared(x)
            got = fft(x, backend="numpy")
            back = ifft(x, backend="numpy")
            for k in range(n):
                self.assertLessEqual(
                    reference.deviation(got[k], forward[k]) ** 2, budget
                )
                exact = (backward[k][0] / n, backward[k][1] / n)
                self.assertLessEqual(
                    reference.deviation(back[k], exact) ** 2 * n * n, budget
                )
            real = [v.real for v in x]
            half = rfft(real, backend="numpy")
            exact_half = reference.exact_dft(real, bins=range(n // 2 + 1))
            for k in range(n // 2 + 1):
                self.assertLessEqual(
                    reference.deviation(half[k], exact_half[k]) ** 2,
                    fast_budget_squared(real),
                )
            self.assertEqual(half[0].imag, 0.0)
            if n % 2 == 0:
                self.assertEqual(half[-1].imag, 0.0)
            signal = irfft(half, n, backend="numpy")
            for a, b in zip(signal, real, strict=True):
                self.assertIsInstance(a, float)
                self.assertAlmostEqual(a, b, delta=1e-13)

    def test_same_refusals_and_conventions(self) -> None:
        """The NumPy backend applies the same conventions and refusals."""
        with self.assertRaises(OverflowError):
            fft([1e308] * 4, backend="numpy")
        self.assertEqual(
            ifft([sys.float_info.max] * 2, backend="numpy")[0],
            complex(sys.float_info.max),
        )
        with self.assertRaises(ValueError):
            fft([1.0, math.nan], backend="numpy")
        with self.assertRaises(ValueError):
            fft([1.0] * 8, backend="numpy", method="radix2")
        with self.assertRaises(ValueError):
            plan_fft(8, backend="numpy", accuracy="reference")
        with self.assertRaises(ValueError):
            plan_rfft(8, backend="numpy", method="direct")
        x = [0.5, -0.25, 3.0, 1.0]
        self.assertEqual(
            fft(x, backend="numpy", norm="forward"),
            tuple(v / 4 for v in fft(x, backend="numpy")),
        )
        with self.assertRaisesRegex(ValueError, "bin 0"):
            irfft([1j, 0.0, 0.0], 4, backend="numpy")
        plan = plan_fft(12, backend="numpy")
        self.assertEqual(
            (plan.method, plan.backend, plan.work), ("auto", "numpy", None)
        )
        self.assertIsNone(plan_rfft(12, backend="numpy").complex_length)


class MissingNumpyTests(unittest.TestCase):
    """Without NumPy the default backend works and the optional one says why."""

    def test_the_numpy_backend_names_the_extra(self) -> None:
        """Without NumPy the backend raises ImportError naming the extra."""
        with mock.patch.object(
            _numpy_backend.importlib, "import_module", side_effect=ImportError("none")
        ):
            with self.assertRaisesRegex(ImportError, "uncertis\\[numerics\\]"):
                plan_fft(8, backend="numpy")
            with self.assertRaisesRegex(ImportError, "uncertis\\[numerics\\]"):
                plan_rfft(8, backend="numpy")
            self.assertEqual(len(plan_fft(8).fft([1.0] * 8)), 8)

    def test_importing_the_package_does_not_import_numpy(self) -> None:
        """Importing the package does not import NumPy."""
        import subprocess

        code = (
            "import sys; import uncertis.numerics.transforms as t; "
            "t.fft([1.0, 2.0, 3.0]); print('numpy' in sys.modules)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        self.assertEqual(result.stdout.strip(), "False")


if __name__ == "__main__":
    unittest.main()
