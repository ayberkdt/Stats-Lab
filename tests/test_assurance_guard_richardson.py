"""Richardson extrapolation must refuse by its documented errors, never divide by zero.

The extrapolation is ``fine + (fine - medium) / (r^p - 1)``. For a ratio
``r`` just above one and a tiny order ``p``, ``pow(r, p) - 1`` rounds to zero
although ``r^p - 1 = expm1(p ln r)`` is small but positive; the true
extrapolation then is huge or not representable and the routine has to say so
with the documented ``OverflowError``, not leak ``ZeroDivisionError``.

The expected values are exact rational or first-order results written out
here: ``r = 2``, ``p = 2`` gives the denominator 3, and for ``p ln r`` below
``1e-8`` the denominator is ``p ln r`` to better than ``1e-8`` relative.

References:
    [REF-ROACHE-1998, Chapters 4-5]; [EQ-VV-002].

"""

from __future__ import annotations

import math
import unittest

from uncertis.uq.verification.solution import richardson_extrapolation

NEXT_ABOVE_ONE = 1.0 + 2.0**-52


class RichardsonExtrapolationUnusablePairs(unittest.TestCase):
    """A ratio and an order whose factor cannot be told from one are refused."""

    def test_vanishing_order_with_unit_ratio_is_an_overflow_error(self) -> None:
        """The smallest ratio above one gives OverflowError for every tiny order."""
        for order in (1e-300, 1e-310, 1e-320, 5e-324):
            with self.subTest(order=order):
                with self.assertRaises(OverflowError):
                    richardson_extrapolation(
                        1.0, 2.0, refinement_ratio=NEXT_ABOVE_ONE, order=order
                    )

    def test_equal_values_need_no_correction(self) -> None:
        """Identical medium and fine values extrapolate to themselves."""
        for order in (1e-300, 5e-324, 1.0):
            with self.subTest(order=order):
                value = richardson_extrapolation(
                    3.5, 3.5, refinement_ratio=NEXT_ABOVE_ONE, order=order
                )
                self.assertEqual(value, 3.5)

    def test_representable_extrapolation_is_returned(self) -> None:
        """A tiny factor with a tiny correction still gives the finite result."""
        medium, fine = 0.0, 1e-310
        for order in (1e-300, 1e-290, 1e-250):
            with self.subTest(order=order):
                factor = order * math.log(NEXT_ABOVE_ONE)
                expected = fine + (fine - medium) / factor
                value = richardson_extrapolation(
                    medium, fine, refinement_ratio=NEXT_ABOVE_ONE, order=order
                )
                self.assertAlmostEqual(value / expected, 1.0, delta=1e-6)


class RichardsonExtrapolationUsualPairs(unittest.TestCase):
    """Ordinary and near-unit ratios keep their exact results."""

    def test_ratio_two_order_two_has_denominator_three(self) -> None:
        """``2^2 - 1 = 3`` so the correction is a third of the difference."""
        value = richardson_extrapolation(1.0, 1.5, refinement_ratio=2.0, order=2.0)
        self.assertAlmostEqual(value, 1.5 + 0.5 / 3.0, places=15)

    def test_ratio_next_above_one_order_one(self) -> None:
        """The denominator is exactly ``2^-52``; so is the sum for these values."""
        value = richardson_extrapolation(
            1.0, 1.0 + 2.0**-30, refinement_ratio=NEXT_ABOVE_ONE, order=1.0
        )
        self.assertAlmostEqual(value / (2.0**22 + 1.0), 1.0, delta=1e-12)

    def test_scales_of_order_give_the_first_order_factor(self) -> None:
        """For ``p ln r`` tiny the factor is ``p ln r`` and the result follows."""
        for order in (1e-12, 1e-9, 1e-6):
            with self.subTest(order=order):
                ratio = 1.0 + 1e-3
                expected = 2.0 + 1.0 / (order * math.log(ratio))
                value = richardson_extrapolation(
                    1.0, 2.0, refinement_ratio=ratio, order=order
                )
                self.assertAlmostEqual(value / expected, 1.0, delta=1e-5)


if __name__ == "__main__":
    unittest.main()
