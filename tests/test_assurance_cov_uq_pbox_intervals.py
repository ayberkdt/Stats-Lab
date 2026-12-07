"""Guard branches of the interval and p-box module.

The expected values are exact interval facts: the square of ``[-3, -2]``
encloses ``[4, 9]`` and may exceed it by an ulp on each side (outward
rounding); the absolute value of an interval is its folded range; a constant
curve has zero spread, so every standardized difference is exactly zero or
infinite by the zero-error convention; and ``x * x`` on a box one ulp wide
cannot be bisected, so the search must stop with ``converged`` false while its
enclosure still contains the true range ``[1, (1 + 2**-52)**2]``.

References:
    [EQ-MEAS-GUM-040] to [EQ-MEAS-GUM-045] for the moments, the interval
    arithmetic and the p-boxes; [REF-JCGM-101-2008] for the input laws.

"""

from __future__ import annotations

import dataclasses
import math
import unittest

from uncertis.stats.distributions import Uniform
from uncertis.uq import (
    Interval,
    PBox,
    check_against_moments,
    interval_abs,
    law_moments,
    linear_curve_moments,
    monotone_range,
    monotonicity_violations,
    pbox_from_interval,
    pbox_sum,
    propagate_functional_laws,
    rectangular_law,
    refine_range,
    triangular_law,
)


class InfiniteVariance:
    """A law with a finite mean and an infinite variance."""

    mean = 0.0
    variance = math.inf


class LawGuardTests(unittest.TestCase):
    """Input-law constructors and moment extraction."""

    def test_halfwidth_must_be_positive(self) -> None:
        """A zero half-width has no rectangular or triangular law."""
        with self.assertRaisesRegex(ValueError, "halfwidth must be positive"):
            rectangular_law(0.0, 0.0)
        with self.assertRaisesRegex(ValueError, "halfwidth must be positive"):
            triangular_law(0.0, -1.0)

    def test_moments_need_a_finite_numeric_variance(self) -> None:
        """An object without moments is a type error; an infinite variance is not."""
        with self.assertRaisesRegex(TypeError, "numeric mean and variance"):
            law_moments(object())
        with self.assertRaisesRegex(ValueError, "no finite mean and variance"):
            law_moments(InfiniteVariance())

    def test_offset_needs_one_entry_per_row(self) -> None:
        """Two coefficient rows and one offset entry disagree."""
        with self.assertRaisesRegex(ValueError, "one entry per row"):
            linear_curve_moments([[1.0], [2.0]], [Uniform(0.0, 1.0)], offset=[0.0])


class ConstantCurveTests(unittest.TestCase):
    """A curve that ignores its input has zero spread."""

    @classmethod
    def setUpClass(cls) -> None:
        """Propagate ``y = 2`` on two grid points from a uniform input."""
        cls.propagation = propagate_functional_laws(
            lambda x, t: 2.0, [Uniform(0.0, 1.0)], [0.0, 1.0], 10, 1
        )

    def test_spread_and_its_error_vanish(self) -> None:
        """Mean 2, uncertainty 0 and zero standard errors."""
        self.assertEqual(self.propagation.estimate, (2.0, 2.0))
        self.assertEqual(self.propagation.standard_uncertainties, (0.0, 0.0))
        self.assertEqual(self.propagation.u_mcse, (0.0, 0.0))

    def test_zero_error_convention_of_the_standardized_difference(self) -> None:
        """Equal means give z = 0 and a mismatch with zero error gives infinity."""
        exact = linear_curve_moments(
            [[0.0], [0.0]], [Uniform(0.0, 1.0)], offset=[2.0, 2.0]
        )
        same = check_against_moments(self.propagation, exact)
        self.assertEqual(same.z_mean, (0.0, 0.0))
        self.assertEqual(same.max_abs_z_u, 0.0)
        shifted = linear_curve_moments(
            [[0.0], [0.0]], [Uniform(0.0, 1.0)], offset=[2.5, 2.0]
        )
        off = check_against_moments(self.propagation, shifted)
        self.assertEqual(off.z_mean, (math.inf, 0.0))
        self.assertEqual(off.max_abs_z_mean, math.inf)

    def test_comparison_refusals(self) -> None:
        """Missing standard errors and a different grid size are refused."""
        exact = linear_curve_moments(
            [[0.0], [0.0]], [Uniform(0.0, 1.0)], offset=[2.0, 2.0]
        )
        bare = dataclasses.replace(self.propagation, mean_mcse=None)
        with self.assertRaisesRegex(ValueError, "no Monte Carlo standard errors"):
            check_against_moments(bare, exact)
        short = linear_curve_moments([[0.0]], [Uniform(0.0, 1.0)], offset=[2.0])
        with self.assertRaisesRegex(ValueError, "same grid"):
            check_against_moments(self.propagation, short)


class IntervalArithmeticTests(unittest.TestCase):
    """Operators with foreign operands, powers, overflow and the hull."""

    def test_foreign_operands_are_not_implemented(self) -> None:
        """Every operator returns ``NotImplemented``, so Python raises ``TypeError``."""
        x = Interval(1.0, 2.0)
        for operation in (
            lambda: x + "a",
            lambda: "a" - x,
            lambda: x * "a",
            lambda: x / "a",
            lambda: "a" / x,
        ):
            with self.assertRaises(TypeError):
                operation()
        self.assertIs(x.__add__("a"), NotImplemented)
        self.assertIs(x.__sub__("a"), NotImplemented)
        self.assertIs(x.__rsub__("a"), NotImplemented)
        self.assertIs(x.__mul__("a"), NotImplemented)
        self.assertIs(x.__truediv__("a"), NotImplemented)
        self.assertIs(x.__rtruediv__("a"), NotImplemented)

    def test_even_power_of_a_negative_interval(self) -> None:
        """``[-3, -2]**2`` encloses ``[4, 9]`` within an ulp on each side."""
        square = Interval(-3.0, -2.0) ** 2
        self.assertLessEqual(square.lo, 4.0)
        self.assertGreaterEqual(square.hi, 9.0)
        self.assertAlmostEqual(square.lo, 4.0, delta=1e-15)
        self.assertAlmostEqual(square.hi, 9.0, delta=2e-15)

    def test_overflow_is_refused(self) -> None:
        """A product beyond the double range is not silently infinite."""
        with self.assertRaisesRegex(ValueError, "overflowed"):
            Interval(1e308, 1e308) * 10.0

    def test_absolute_value_and_hull(self) -> None:
        """``|[2, 3]| = [2, 3]``, ``|[-3, -2]| = [2, 3]``; the hull spans both."""
        positive = interval_abs(Interval(2.0, 3.0))
        negative = interval_abs(Interval(-3.0, -2.0))
        self.assertEqual((positive.lo, positive.hi), (2.0, 3.0))
        self.assertEqual((negative.lo, negative.hi), (2.0, 3.0))
        hull = Interval(0.0, 1.0).hull(Interval(4.0, 5.0))
        self.assertEqual((hull.lo, hull.hi), (0.0, 5.0))


class RangeSearchTests(unittest.TestCase):
    """Monotone ranges and the branch-and-bound search."""

    def test_non_finite_function_value_is_refused(self) -> None:
        """A corner value of infinity has no enclosure."""
        with self.assertRaisesRegex(ValueError, "non-finite"):
            monotone_range(lambda x: math.inf, [(0.0, 1.0)], [1])

    def test_violation_search_argument_checks(self) -> None:
        """Wrong direction count and too few scan points are refused."""
        with self.assertRaisesRegex(ValueError, "one of -1, 0, 1 per input"):
            monotonicity_violations(lambda x: x[0], [(0.0, 1.0)], [1, 1])
        with self.assertRaisesRegex(ValueError, "at least 2"):
            monotonicity_violations(lambda x: x[0], [(0.0, 1.0)], [1], points=1)

    def test_box_one_ulp_wide_cannot_be_bisected(self) -> None:
        """The search stops unconverged and the enclosure still holds the range."""
        top = math.nextafter(1.0, 2.0)
        result = refine_range(lambda b: b[0] * b[0], [(1.0, top)], tolerance=0.0)
        self.assertFalse(result.converged)
        self.assertLessEqual(result.lower, 1.0)
        self.assertGreaterEqual(result.upper, top * top)


class PBoxGuardTests(unittest.TestCase):
    """Cell-end validation and the vacuous p-box."""

    def test_cell_ends_must_not_be_nan(self) -> None:
        """A NaN end has no order."""
        with self.assertRaisesRegex(ValueError, "NaN"):
            PBox((math.nan,), (1.0,))

    def test_vacuous_box_arguments(self) -> None:
        """The count must be a positive integer and the ends ordered."""
        with self.assertRaisesRegex(ValueError, "positive integer"):
            pbox_from_interval(0.0, 1.0, 0)
        with self.assertRaisesRegex(ValueError, "must not exceed hi"):
            pbox_from_interval(2.0, 1.0, 3)
        box = pbox_from_interval(0.0, 1.0, 3)
        self.assertEqual((box.lower, box.upper), ((0.0,) * 3, (1.0,) * 3))

    def test_sum_of_opposite_infinite_ends_is_undefined(self) -> None:
        """``-inf + inf`` has no value, so the sum is refused."""
        left = PBox((-math.inf,), (0.0,))
        right = PBox((0.0,), (math.inf,))
        with self.assertRaisesRegex(ValueError, "opposite infinite ends"):
            pbox_sum(left, PBox((math.inf,), (math.inf,)))
        self.assertEqual(pbox_sum(left, right).n, 1)


if __name__ == "__main__":
    unittest.main()
