"""The modal assurance criterion does not depend on the unit of a shape.

``MAC = (a' b)^2 / ((a' a)(b' b))`` is a ratio of fourth-degree quantities.
Formed from the shapes as given, the products overflow for components above
about ``1e77`` and lose their bits below about ``1e-77``: the pair of these
tests, whose criterion is ``121/196``, gave ``0.6667`` at ``2^-270`` and
``1.0`` at ``2^531``, where a quotient of two infinities is not a number.
The expected values here are exact rational numbers.
"""

from __future__ import annotations

import unittest
from fractions import Fraction

from uncertis.inverse.identification.modal import mac

FIRST = (1.0, 2.0, 3.0)
SECOND = (3.0, 1.0, 2.0)
# (3 + 2 + 6)^2 / (14 * 14)
EXPECTED = 121.0 / 196.0
EXPONENTS = (-1000, -664, -531, -332, -270, 0, 256, 332, 531, 664, 997)


def scaled(vector: tuple[float, ...], exponent: int) -> tuple[float, ...]:
    """Return the vector multiplied by a power of two, which is exact."""
    return tuple(value * 2.0**exponent for value in vector)


def exact_mac(first: tuple[float, ...], second: tuple[float, ...]) -> Fraction:
    """Return the criterion in rational arithmetic."""
    a = [Fraction(value) for value in first]
    b = [Fraction(value) for value in second]
    cross = sum(x * y for x, y in zip(a, b, strict=True))
    return cross * cross / (sum(x * x for x in a) * sum(y * y for y in b))


class TestModalAssuranceCriterionUnit(unittest.TestCase):
    """The criterion of two shapes at units from ``2^-1000`` to ``2^997``."""

    def test_same_unit_for_both_shapes(self) -> None:
        """Both shapes multiplied by the same power of two give 121/196."""
        for exponent in EXPONENTS:
            with self.subTest(exponent=exponent):
                value = mac(scaled(FIRST, exponent), scaled(SECOND, exponent))
                self.assertAlmostEqual(value, EXPECTED, places=15)

    def test_different_units_for_the_two_shapes(self) -> None:
        """Each shape has its own unit; the criterion is the same."""
        for left in (-997, -332, 332, 997):
            for right in (-997, -332, 332, 997):
                with self.subTest(left=left, right=right):
                    value = mac(scaled(FIRST, left), scaled(SECOND, right))
                    self.assertAlmostEqual(value, EXPECTED, places=15)

    def test_orthogonal_shapes_stay_orthogonal(self) -> None:
        """Orthogonal shapes give zero at every unit."""
        for exponent in (-531, 332, 531, 997):
            with self.subTest(exponent=exponent):
                first = scaled((1.0, 1.0, 0.0), exponent)
                second = scaled((1.0, -1.0, 5.0), exponent)
                self.assertEqual(mac(first, second), 0.0)

    def test_parallel_shapes_stay_parallel(self) -> None:
        """Parallel shapes of opposite sign and very different size give one."""
        for exponent in (-531, 332, 531, 997):
            with self.subTest(exponent=exponent):
                first = scaled(FIRST, exponent)
                second = scaled((-3.0, -6.0, -9.0), -exponent)
                self.assertAlmostEqual(mac(first, second), 1.0, places=15)

    def test_subnormal_shape(self) -> None:
        """A shape of subnormal components is scaled up exactly."""
        tiny = 5e-324
        value = mac((3.0 * tiny, 6.0 * tiny, 9.0 * tiny), SECOND)
        self.assertAlmostEqual(value, EXPECTED, places=15)

    def test_components_of_very_different_size(self) -> None:
        """Components that differ by ``2^1200`` within a shape."""
        first = (2.0**600, 2.0**-600, 3.0 * 2.0**600)
        second = (1.0, 2.0**300, 2.0)
        expected = float(exact_mac(first, second))
        self.assertAlmostEqual(mac(first, second) / expected, 1.0, places=13)

    def test_ordinary_shapes_agree_with_exact_arithmetic(self) -> None:
        """At ordinary magnitudes the value is the exact one to rounding."""
        cases = (
            ((0.31, -0.74, 0.52, 0.11), (0.29, -0.70, 0.61, 0.05)),
            ((1.0, 2.0), (-3.0, -6.0)),
            ((1e-3, 4e2, -7.5), (2.5e5, 1e-8, 3.0)),
        )
        for first, second in cases:
            with self.subTest(first=first):
                expected = min(1.0, float(exact_mac(first, second)))
                self.assertAlmostEqual(mac(first, second), expected, delta=4e-16)

    def test_zero_shape_is_still_refused(self) -> None:
        """A zero vector has no direction."""
        with self.assertRaisesRegex(ValueError, "nonzero"):
            mac((0.0, 0.0, 0.0), SECOND)
        with self.assertRaisesRegex(ValueError, "nonzero"):
            mac(FIRST, (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
