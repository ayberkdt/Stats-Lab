"""Output-level tests of ``uncertis.numerics.transforms`` convolutions.

Every comparison is with the exact sums of ``tests/convolution_reference.py``
(integer arithmetic on the dyadic inputs), which does not import the code
under test. Two budgets are used and they are different statements:

- the direct sum is held to ``2 u sum_j |a_j| |b_(k-j)|`` at every output,
  a bound that follows from one rounding per product and one for the sum;
- the transform routes are held to a threshold of the order of
  ``u log2(L) ||a||_2 ||b||_2``, the same for every output. It is a test
  threshold, not a theorem.

A round trip is never used as evidence, and neither is agreement between two
routes of the library.

References:
    [EQ-NUM-CONV-001] to [EQ-NUM-CONV-005], [REF-STOCKHAM-1966],
    [REF-HIGHAM-2002].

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
    CONVOLUTION_METHODS,
    CONVOLUTION_MODES,
    ConvolutionPlan,
    circular_convolve,
    circular_method,
    convolve,
    plan_convolution,
)

HAVE_NUMPY = importlib.util.find_spec("numpy") is not None
SLOW = os.environ.get("UNCERTIS_SLOW") == "1"

LENGTHS = (1, 2, 3, 4, 5, 7, 16, 31, 32, 63, 64, 127, 128, 255, 256)
TRANSFORM_METHODS = ("fft", "overlap_add", "overlap_save")


def real_sequence(n: int, seed: int) -> list[float]:
    """Return ``n`` reals in ``(-1, 1)`` from a seeded generator."""
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(n)]


def complex_sequence(n: int, seed: int) -> list[complex]:
    """Return ``n`` complex numbers in the unit square from a seeded generator."""
    rng = random.Random(seed)
    return [complex(rng.uniform(-1.0, 1.0), rng.uniform(-1.0, 1.0)) for _ in range(n)]


def mode_range(m: int, n: int, mode: str) -> tuple[int, int]:
    """Return the slice of the full convolution that a mode keeps, by its definition."""
    if mode == "full":
        return 0, m + n - 1
    if mode == "same":
        start = (n - 1) // 2
        return start, start + m
    return min(m, n) - 1, max(m, n)


class ExactTestCase(unittest.TestCase):
    """Assertions against the exact reference."""

    def assert_direct(self, got, a, b, start, label) -> None:
        """Hold every output to the bound of the direct sum."""
        exact = reference.exact_convolution(a, b, range(start, start + len(got)))
        for offset, (value, truth) in enumerate(zip(got, exact, strict=True)):
            k = start + offset
            budget = reference.direct_budget(a, b, k)
            deviation = reference.deviation(value, truth)
            self.assertLessEqual(deviation, budget, f"{label}: output {k}")

    def assert_transform(self, got, a, b, start, size, label) -> None:
        """Hold every output to the threshold of a transform route."""
        exact = reference.exact_convolution(a, b, range(start, start + len(got)))
        budget = reference.transform_budget_squared(a, b, size)
        for offset, (value, truth) in enumerate(zip(got, exact, strict=True)):
            deviation = reference.deviation(value, truth)
            self.assertLessEqual(
                deviation * deviation, budget, f"{label}: output {start + offset}"
            )


class LinearConvolutionTests(ExactTestCase):
    """Every method and mode against the exact sums."""

    def pairs(self):
        """Yield length pairs: equal, long-short and short-long."""
        for index, m in enumerate(LENGTHS):
            yield m, m
            yield m, LENGTHS[(index * 5 + 3) % len(LENGTHS)]
            yield LENGTHS[(index * 7 + 1) % len(LENGTHS)], m

    def test_direct_real_within_the_bound_of_its_products(self) -> None:
        """Direct real within the bound of its products."""
        for m, n in self.pairs():
            a, b = real_sequence(m, 11 * m + n), real_sequence(n, 13 * n + m)
            for mode in CONVOLUTION_MODES:
                start, stop = mode_range(m, n, mode)
                got = convolve(a, b, mode=mode, method="direct")
                self.assertEqual(len(got), stop - start)
                self.assertTrue(all(type(value) is float for value in got))
                self.assert_direct(got, a, b, start, f"direct {m}x{n} {mode}")

    def test_direct_complex_within_the_bound_of_its_products(self) -> None:
        """Direct complex within the bound of its products."""
        for m, n in ((1, 1), (2, 3), (5, 5), (7, 16), (31, 4), (64, 63), (127, 9)):
            a, b = complex_sequence(m, m + 100 * n), complex_sequence(n, 7 * m + n)
            for mode in CONVOLUTION_MODES:
                start, _ = mode_range(m, n, mode)
                got = convolve(a, b, mode=mode, method="direct")
                self.assertTrue(all(type(value) is complex for value in got))
                self.assert_direct(got, a, b, start, f"direct complex {m}x{n} {mode}")

    def test_transform_routes_real(self) -> None:
        """Transform routes real."""
        for m, n in self.pairs():
            a, b = real_sequence(m, 3 * m + n), real_sequence(n, 5 * n + m)
            for method in TRANSFORM_METHODS:
                for mode in CONVOLUTION_MODES:
                    plan = plan_convolution(m, n, mode=mode, method=method)
                    got = convolve(a, b, mode=mode, method=method)
                    self.assertEqual(len(got), plan.output_length)
                    self.assertTrue(all(type(value) is float for value in got))
                    self.assert_transform(
                        got,
                        a,
                        b,
                        plan.start,
                        plan.transform_length,
                        f"{method} {m}x{n} {mode}",
                    )

    def test_transform_routes_complex(self) -> None:
        """Transform routes complex."""
        for m, n in (
            (1, 1),
            (2, 3),
            (5, 5),
            (7, 16),
            (31, 4),
            (64, 63),
            (127, 9),
            (255, 256),
        ):
            a, b = complex_sequence(m, m + 31 * n), complex_sequence(n, 17 * m + n)
            for method in TRANSFORM_METHODS:
                for mode in CONVOLUTION_MODES:
                    plan = plan_convolution(m, n, mode=mode, method=method, real=False)
                    got = convolve(a, b, mode=mode, method=method)
                    self.assertTrue(all(type(value) is complex for value in got))
                    self.assert_transform(
                        got,
                        a,
                        b,
                        plan.start,
                        plan.transform_length,
                        f"{method} complex {m}x{n} {mode}",
                    )

    def test_one_complex_item_makes_the_result_complex(self) -> None:
        """One complex item makes the result complex."""
        a = [1.0, 2.0, 3.0]
        b = [1.0, complex(0.0, 1.0)]
        for method in ("direct", "fft"):
            got = convolve(a, b, method=method)
            self.assertTrue(all(type(value) is complex for value in got))
            self.assert_transform(got, a, b, 0, 8, method)
        self.assertEqual(
            convolve(a, b, method="direct"),
            (complex(1, 0), complex(2, 1), complex(3, 2), complex(0, 3)),
        )

    def test_block_lengths_do_not_change_the_result_beyond_rounding(self) -> None:
        """Block lengths do not change the result beyond rounding."""
        a, b = real_sequence(203, 1), real_sequence(17, 2)
        for method in ("overlap_add", "overlap_save"):
            for block in (1, 2, 16, 17, 18, 64, 203, 500):
                plan = plan_convolution(203, 17, method=method, block=block)
                self.assertEqual(plan.method, method)
                self.assertGreaterEqual(plan.transform_length, block + 17 - 1)
                got = convolve(a, b, method=method, block=block)
                self.assert_transform(
                    got, a, b, 0, plan.transform_length, f"{method} block {block}"
                )
                swapped = convolve(b, a, method=method, block=block)
                self.assert_transform(
                    swapped, b, a, 0, plan.transform_length, f"{method} swapped {block}"
                )

    def test_integer_input_is_exact_by_the_direct_sum(self) -> None:
        """Integer input is exact by the direct sum."""
        rng = random.Random(5)
        a = [float(rng.randrange(-1000, 1000)) for _ in range(40)]
        b = [float(rng.randrange(-1000, 1000)) for _ in range(23)]
        exact = reference.exact_convolution(a, b)
        got = convolve(a, b, method="direct")
        self.assertEqual([Fraction(value) for value in got], [e[0] for e in exact])

    def test_known_small_cases(self) -> None:
        """Known small cases."""
        self.assertEqual(
            convolve([1.0, 2.0, 3.0], [0.0, 1.0, 0.5]), (0.0, 1.0, 2.5, 4.0, 1.5)
        )
        self.assertEqual(
            convolve([1.0, 2.0, 3.0], [0.0, 1.0, 0.5], mode="same"), (1.0, 2.5, 4.0)
        )
        self.assertEqual(
            convolve([1.0, 2.0, 3.0], [0.0, 1.0, 0.5], mode="valid"), (2.5,)
        )
        # "same" keeps the length of the first argument, also when it is shorter.
        self.assertEqual(
            convolve([1.0, 1.0], [1.0, 2.0, 3.0, 4.0], mode="same"), (3.0, 5.0)
        )
        self.assertEqual(
            convolve([1.0, 1.0], [1.0, 2.0, 3.0, 4.0], mode="valid"), (3.0, 5.0, 7.0)
        )
        # A unit impulse at index d delays by d.
        a = real_sequence(9, 3)
        self.assertEqual(convolve(a, [0.0, 0.0, 1.0], method="direct"), (0.0, 0.0, *a))
        self.assertEqual(convolve(a, [1.0], method="direct"), tuple(a))

    def test_the_order_of_the_arguments_does_not_change_the_direct_result(self) -> None:
        """The order of the arguments does not change the direct result."""
        a, b = real_sequence(37, 4), real_sequence(12, 5)
        self.assertEqual(
            convolve(a, b, method="direct"), convolve(b, a, method="direct")
        )


class DynamicRangeTests(ExactTestCase):
    """What each route keeps of an output far below the others."""

    def test_direct_keeps_small_outputs_relatively_accurate(self) -> None:
        """Direct keeps small outputs relatively accurate."""
        a = [1.0, 1e-30, 3e-60]
        b = [1.0, 2e-30, 5e-60]
        got = convolve(a, b, method="direct")
        exact = reference.exact_convolution(a, b)
        for value, truth in zip(got, exact, strict=True):
            self.assertLessEqual(
                abs(Fraction(value) - truth[0]),
                4 * reference.UNIT_ROUNDOFF * abs(truth[0]),
            )

    def test_transform_route_loses_them_and_the_planner_avoids_it_here(self) -> None:
        """Transform route loses them and the planner avoids it here."""
        a = [1.0, 1e-30, 3e-60]
        b = [1.0, 2e-30, 5e-60]
        got = convolve(a, b, method="fft")
        exact = reference.exact_convolution(a, b)
        # Still inside its own (absolute) threshold ...
        self.assert_transform(got, a, b, 0, 8, "fft dynamic range")
        # ... but the last output, 1.5e-119, is not resolved by it.
        self.assertGreater(abs(Fraction(got[4]) - exact[4][0]), abs(exact[4][0]) / 2)
        self.assertEqual(plan_convolution(3, 3).method, "direct")
        self.assertEqual(convolve(a, b), convolve(a, b, method="direct"))

    def test_severe_cancellation_is_exact_by_the_direct_sum(self) -> None:
        """Severe cancellation is exact by the direct sum."""
        a = [1e16, 1.0, -1e16, 1.0]
        b = [1.0, 1.0, 1.0, 1.0]
        got = convolve(a, b, method="direct")
        # The products are exact here, so every output is the correctly
        # rounded exact sum; a running sum returns 0.0 where 2.0 belongs.
        exact = reference.exact_convolution(a, b)
        self.assertEqual(got, tuple(float(truth[0]) for truth in exact))
        self.assertEqual(got[2:4], (1.0, 2.0))


class ScaleTests(ExactTestCase):
    """Inputs at the edges of the binary64 range."""

    def test_near_overflow_inputs_with_a_representable_result(self) -> None:
        """Near overflow inputs with a representable result."""
        a = [1e308, 1e308, 1e308, 1e308]
        b = [0.25, 0.25, 0.25, 0.25]
        exact = reference.exact_convolution(a, b)
        for method in CONVOLUTION_METHODS:
            got = convolve(a, b, method=method)
            self.assertTrue(all(math.isfinite(value) for value in got), method)
            for value, truth in zip(got, exact, strict=True):
                self.assertLessEqual(
                    abs(Fraction(value) - truth[0]),
                    Fraction(1e308) * Fraction(1, 2**44),
                )

    def test_a_partial_sum_that_overflows_does_not_reach_the_result(self) -> None:
        """A partial sum that overflows does not reach the result."""
        # Output 2 is 1e308 * (1 + 1 - 1); a running or tracked partial sum
        # of the first two products is 2e308.
        a = [1e308, 1e308, 1e308]
        b = [-1.0, 1.0, 1.0]
        self.assertEqual(convolve(a, b, mode="valid", method="direct"), (1e308,))
        # Output 3 of the full convolution is 2e308 and is refused.
        with self.assertRaises(OverflowError):
            convolve(a, b, method="direct")

    def test_products_that_overflow_but_cancel(self) -> None:
        """Products that overflow but cancel."""
        a = [1e200, 1e200]
        b = [1e200, -1e200]
        for method in ("direct", "fft"):
            self.assertEqual(circular_convolve(a, b, method=method), (0.0, 0.0), method)

    def test_an_unrepresentable_output_is_refused_not_returned(self) -> None:
        """An unrepresentable output is refused not returned."""
        for method in CONVOLUTION_METHODS:
            with self.assertRaises(OverflowError, msg=method):
                convolve([1e200, 1.0], [1e200, 1.0], method=method)
        for method in ("direct", "fft"):
            with self.assertRaises(OverflowError, msg=method):
                circular_convolve([1e308, 1e308], [1.0, 1.0], method=method)

    def test_subnormal_inputs(self) -> None:
        """Subnormal inputs."""
        tiny = 5e-324
        a = [tiny, tiny, tiny]
        b = [1.0, 2.0]
        expected = (tiny, 3 * tiny, 3 * tiny, 2 * tiny)
        for method in CONVOLUTION_METHODS:
            self.assertEqual(convolve(a, b, method=method), expected, method)

    def test_tiny_inputs_keep_their_bits_on_the_transform_route(self) -> None:
        """Tiny inputs keep their bits on the transform route."""
        a = [value * 2.0**-600 for value in real_sequence(40, 8)]
        b = [value * 2.0**-400 for value in real_sequence(40, 9)]
        for method in TRANSFORM_METHODS:
            plan = plan_convolution(40, 40, method=method)
            got = convolve(a, b, method=method)
            self.assert_transform(got, a, b, 0, plan.transform_length, method)

    def test_zero_input_gives_zeros(self) -> None:
        """Zero input gives zeros."""
        for method in CONVOLUTION_METHODS:
            self.assertEqual(
                convolve([0.0, 0.0, 0.0], [1.0, 2.0], method=method), (0.0,) * 4
            )
        self.assertEqual(convolve([0j, 0j], [1.0], method="fft"), (0j, 0j))


class CircularConvolutionTests(ExactTestCase):
    """The circular convolution of exactly the length given."""

    def assert_circular(self, got, a, b, method) -> None:
        """Compare with the exact wrapped sums."""
        exact = reference.exact_circular_convolution(a, b)
        n = len(a)
        budget = reference.transform_budget_squared(a, b, n)
        for k, (value, truth) in enumerate(zip(got, exact, strict=True)):
            deviation = reference.deviation(value, truth)
            self.assertLessEqual(deviation * deviation, budget, f"{method} n={n} k={k}")

    def test_every_length_real_and_complex(self) -> None:
        """Every length real and complex."""
        for n in LENGTHS + (6, 10, 12, 30, 97, 100, 210):
            for make in (real_sequence, complex_sequence):
                a, b = make(n, 3 * n + 1), make(n, 5 * n + 2)
                for method in ("direct", "fft", "auto"):
                    got = circular_convolve(a, b, method=method)
                    self.assertEqual(len(got), n)
                    self.assert_circular(got, a, b, method)

    def test_no_padding_is_applied(self) -> None:
        """No padding is applied."""
        # With padding to 4 the result of a length-3 pair would be the linear
        # convolution; the wrapped terms distinguish the two.
        a, b = [1.0, 2.0, 3.0], [1.0, 1.0, 1.0]
        for method in ("direct", "fft"):
            got = circular_convolve(a, b, method=method)
            for value in got:
                self.assertAlmostEqual(value, 6.0, places=13)
        self.assertEqual(circular_convolve(a, b, method="direct"), (6.0, 6.0, 6.0))

    def test_unequal_lengths_are_refused(self) -> None:
        """Unequal lengths are refused."""
        with self.assertRaisesRegex(ValueError, "same length"):
            circular_convolve([1.0, 2.0], [1.0, 2.0, 3.0])

    def test_auto_reports_its_choice(self) -> None:
        """Auto reports its choice."""
        self.assertEqual(circular_method(4), "direct")
        self.assertEqual(circular_method(4096), "fft")
        self.assertEqual(circular_method(4096, method="direct"), "direct")
        a, b = real_sequence(300, 1), real_sequence(300, 2)
        self.assertEqual(
            circular_convolve(a, b),
            circular_convolve(a, b, method=circular_method(300)),
        )


class PlanTests(unittest.TestCase):
    """What ``plan_convolution`` reports and what ``"auto"`` chooses."""

    def test_modes_define_the_range(self) -> None:
        """Modes define the range."""
        for m in (1, 2, 5, 8, 33):
            for n in (1, 2, 5, 8, 33):
                for mode in CONVOLUTION_MODES:
                    plan = plan_convolution(m, n, mode=mode)
                    self.assertIsInstance(plan, ConvolutionPlan)
                    self.assertEqual((plan.start, plan.stop), mode_range(m, n, mode))
                    self.assertEqual(plan.output_length, plan.stop - plan.start)
                    self.assertNotEqual(plan.method, "auto")
                    self.assertGreater(plan.work, 0.0)

    def test_padded_length_leaves_the_wanted_outputs_free_of_wrap_around(self) -> None:
        """Padded length leaves the wanted outputs free of wrap around."""
        for m in (1, 3, 8, 21, 64, 100):
            for n in (1, 2, 9, 64, 257):
                for mode in CONVOLUTION_MODES:
                    plan = plan_convolution(m, n, mode=mode, method="fft")
                    needed = max(m, n, plan.stop, m + n - 1 - plan.start)
                    self.assertGreaterEqual(plan.transform_length, needed)
                    self.assertIsNone(plan.block)
        # The valid part needs only the longer length, not the full one.
        self.assertLess(
            plan_convolution(1000, 1000, mode="valid", method="fft").transform_length,
            1999,
        )

    def test_auto_choices(self) -> None:
        """Auto choices."""
        self.assertEqual(plan_convolution(8, 8).method, "direct")
        self.assertEqual(plan_convolution(100000, 3).method, "direct")
        self.assertEqual(plan_convolution(4096, 4096).method, "fft")
        self.assertEqual(plan_convolution(4096, 4096, real=False).method, "fft")
        long_short = plan_convolution(200000, 256)
        self.assertEqual(long_short.method, "overlap_add")
        self.assertEqual(long_short.block, long_short.transform_length - 256 + 1)
        self.assertLess(long_short.transform_length, 200000)

    def test_auto_is_the_cheapest_of_the_three_by_the_model(self) -> None:
        """Auto is the cheapest of the three by the model."""
        for m, n in (
            (8, 8),
            (64, 64),
            (300, 300),
            (5000, 40),
            (5000, 600),
            (70000, 100),
        ):
            chosen = plan_convolution(m, n)
            works = {
                method: plan_convolution(m, n, method=method).work
                for method in ("direct", "fft", "overlap_add")
            }
            self.assertEqual(chosen.work, min(works.values()), (m, n))
            self.assertEqual(chosen.work, works[chosen.method])

    def test_auto_runs_what_the_plan_names(self) -> None:
        """Auto runs what the plan names."""
        for m, n in ((8, 8), (300, 300), (3000, 40)):
            a, b = real_sequence(m, m), real_sequence(n, n)
            plan = plan_convolution(m, n)
            self.assertEqual(convolve(a, b), convolve(a, b, method=plan.method), (m, n))


class ValidationTests(unittest.TestCase):
    """Refusals."""

    def test_bad_sequences(self) -> None:
        """Bad sequences."""
        for bad in ([], (), "abc", b"abc", 3.0, None):
            with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                convolve(bad, [1.0])
            with self.assertRaises((TypeError, ValueError), msg=repr(bad)):
                convolve([1.0], bad)
        with self.assertRaisesRegex(ValueError, "a must be non-empty"):
            convolve([], [1.0])
        with self.assertRaisesRegex(ValueError, "b must be non-empty"):
            convolve([1.0], [])
        for bad in (math.nan, math.inf, -math.inf, complex(0.0, math.nan)):
            with self.assertRaises(ValueError, msg=repr(bad)):
                convolve([1.0, bad], [1.0])
            with self.assertRaises(ValueError, msg=repr(bad)):
                circular_convolve([1.0, 2.0], [1.0, bad])
        for bad in (True, "1.0", None, [1.0]):
            with self.assertRaises(TypeError, msg=repr(bad)):
                convolve([1.0, bad], [1.0])

    def test_bad_options(self) -> None:
        """Bad options."""
        with self.assertRaises(ValueError):
            convolve([1.0], [1.0], mode="wrap")
        with self.assertRaises(ValueError):
            convolve([1.0], [1.0], method="radix2")
        with self.assertRaises(ValueError):
            convolve([1.0], [1.0], backend="fftw")
        with self.assertRaises(ValueError):
            circular_convolve([1.0], [1.0], method="overlap_add")
        with self.assertRaisesRegex(ValueError, "block is used only"):
            convolve([1.0, 2.0], [1.0], method="fft", block=4)
        with self.assertRaises(ValueError):
            convolve([1.0, 2.0], [1.0], method="overlap_add", block=0)
        with self.assertRaises(TypeError):
            convolve([1.0, 2.0], [1.0], method="overlap_add", block=2.0)
        with self.assertRaises(TypeError):
            plan_convolution(4.0, 4)
        with self.assertRaises(ValueError):
            plan_convolution(0, 4)
        with self.assertRaises(TypeError):
            plan_convolution(4, 4, real=1)
        with self.assertRaises(TypeError):
            circular_method(True)


@unittest.skipUnless(HAVE_NUMPY, "NumPy is not installed")
class NumpyTests(ExactTestCase):
    """The optional backend and an independent implementation."""

    def test_numpy_convolve_agrees(self) -> None:
        """Numpy convolve agrees."""
        import numpy

        for m, n in ((5, 5), (64, 9), (255, 256), (1000, 37)):
            a, b = real_sequence(m, m), real_sequence(n, n + 1)
            want = numpy.convolve(a, b)
            for method in CONVOLUTION_METHODS:
                got = convolve(a, b, method=method)
                self.assertLess(
                    max(abs(g - w) for g, w in zip(got, want, strict=True)), 1e-12
                )

    def test_numpy_backend_within_the_threshold(self) -> None:
        """Numpy backend within the threshold."""
        for m, n in ((5, 5), (64, 9), (255, 256)):
            for make in (real_sequence, complex_sequence):
                a, b = make(m, m), make(n, n + 1)
                for method in TRANSFORM_METHODS:
                    plan = plan_convolution(
                        m, n, method=method, real=make is real_sequence
                    )
                    got = convolve(a, b, method=method, backend="numpy")
                    self.assert_transform(
                        got, a, b, 0, plan.transform_length, f"numpy {method}"
                    )
        a, b = real_sequence(97, 1), real_sequence(97, 2)
        got = circular_convolve(a, b, method="fft", backend="numpy")
        exact = reference.exact_circular_convolution(a, b)
        budget = reference.transform_budget_squared(a, b, 97)
        for value, truth in zip(got, exact, strict=True):
            self.assertLessEqual(reference.deviation(value, truth) ** 2, budget)


class LongLengthTests(ExactTestCase):
    """Long records: chosen outputs against the exact sums."""

    def chosen(self, total: int) -> list[int]:
        """Return output indices at the ends, the middle and at random."""
        rng = random.Random(total)
        fixed = [0, 1, total // 2, total - 1, total // 3, total - 2]
        return sorted(set(fixed + [rng.randrange(total) for _ in range(6)]))

    def check(self, m: int, n: int, methods) -> None:
        """Compare chosen outputs of a convolution of two lengths."""
        a, b = real_sequence(m, m + n), real_sequence(n, m - n)
        indices = self.chosen(m + n - 1)
        exact = reference.exact_convolution(a, b, indices)
        for method in methods:
            plan = plan_convolution(m, n, method=method)
            got = convolve(a, b, method=method)
            self.assertEqual(len(got), m + n - 1)
            budget = reference.transform_budget_squared(a, b, plan.transform_length)
            for k, truth in zip(indices, exact, strict=True):
                deviation = reference.deviation(got[k], truth)
                self.assertLessEqual(
                    deviation * deviation, budget, f"{method} {m}x{n} k={k}"
                )

    def test_lengths_near_one_thousand(self) -> None:
        """Lengths near one thousand."""
        for m in (997, 1000, 1024, 1025):
            self.check(m, m, ("fft",))
            self.check(m, 31, TRANSFORM_METHODS)

    def test_lengths_near_four_thousand(self) -> None:
        """Lengths near four thousand."""
        for m in (4093, 4096):
            self.check(m, m, ("fft",))
            self.check(m, 127, ("overlap_add", "overlap_save"))

    def test_longer_records(self) -> None:
        """Longer records."""
        lengths = (16384, 16385, 65536, 100000) if SLOW else (16384, 16385)
        for m in lengths:
            self.check(m, 255, ("overlap_add",))
        self.check(16385, 16384, ("fft",))
        if SLOW:
            self.check(65536, 65536, ("fft",))
            self.check(100000, 1000, ("fft", "overlap_save"))


if __name__ == "__main__":
    unittest.main()
