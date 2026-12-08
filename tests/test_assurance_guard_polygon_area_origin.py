"""Origin and unit guards for ``polygon_area``.

The area and the orientation of a polygon do not depend on where the polygon
lies, and scale with the product of the two length units. The shoelace sum
of products of coordinates cancels when the polygon is far from the origin,
so the routine works with the vertices relative to the first one.

Expected values: polygons with dyadic vertices (multiples of 1/4) whose area
is derived by hand in the test (a rectangle is base times height, a triangle
half of it, the L-shaped and dart-shaped polygons are sums of rectangles and
a hand-evaluated shoelace sum), and a twelve-vertex polygon whose area is the
exact rational shoelace sum of the very doubles that are passed. All the
arithmetic on such data is exact in binary floating point (offsets up to
``2^50`` leave multiples of 1/4 exact, products stay below 53 bits), and a
power-of-two unit is an exact scaling, so the area is compared for equality.

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.measurement import polygon_area

RECTANGLE = [(0.0, 0.0), (2.0, 0.0), (2.0, 1.5), (0.0, 1.5)]
TRIANGLE = [(0.0, 0.0), (3.0, 0.0), (0.0, 2.0)]
L_SHAPE = [(0.0, 0.0), (4.0, 0.0), (4.0, 1.0), (1.0, 1.0), (1.0, 3.0), (0.0, 3.0)]
DART = [(0.0, 0.0), (4.0, 0.0), (1.0, 1.0), (0.0, 4.0)]
SHAPES = {
    "rectangle": (RECTANGLE, 3.0),
    "triangle": (TRIANGLE, 3.0),
    "L shape": (L_SHAPE, 6.0),
    "dart": (DART, 4.0),
}
OFFSETS = [0.0, 8.0, 2.0**20, 2.0**26, 2.0**30, 2.0**40, 2.0**50]


def _move(
    points: list[tuple[float, float]], dx: float, dy: float
) -> list[tuple[float, float]]:
    """Return the vertices translated by ``(dx, dy)``.

    Args:
        points: Vertices.
        dx: Offset added to every abscissa.
        dy: Offset added to every ordinate.

    Returns:
        The moved vertices.

    """
    return [(a + dx, b + dy) for a, b in points]


def _exact_signed_area(points: list[tuple[float, float]]) -> Fraction:
    """Return the exact shoelace area of the doubles given.

    Args:
        points: Vertices.

    Returns:
        ``(1/2) sum (x_i y_{i+1} - x_{i+1} y_i)`` in rational arithmetic.

    """
    total = Fraction(0)
    for (a, b), (c, d) in zip(points, points[1:] + points[:1], strict=True):
        total += Fraction(a) * Fraction(d) - Fraction(c) * Fraction(b)
    return total / 2


class PolygonAreaOriginTests(unittest.TestCase):
    """Area and orientation far from the origin."""

    def test_offsets_in_each_coordinate_and_both(self) -> None:
        """Every shape keeps its area and orientation at any offset, either sign."""
        for name, (shape, area) in SHAPES.items():
            for offset in OFFSETS:
                for sign in (1.0, -1.0):
                    for dx, dy in (
                        (offset, 0.0),
                        (0.0, offset),
                        (offset, offset),
                        (offset, -offset),
                    ):
                        with self.subTest(shape=name, dx=sign * dx, dy=sign * dy):
                            result = polygon_area(_move(shape, sign * dx, sign * dy))
                            self.assertEqual(result.area, area)
                            self.assertEqual(result.signed_area, area)
                            self.assertEqual(result.orientation, "counterclockwise")

    def test_reversed_vertices_are_clockwise(self) -> None:
        """Reversing the vertices flips the sign of the signed area only."""
        for name, (shape, area) in SHAPES.items():
            for offset in OFFSETS:
                with self.subTest(shape=name, offset=offset):
                    result = polygon_area(_move(shape[::-1], offset, offset))
                    self.assertEqual(result.area, area)
                    self.assertEqual(result.signed_area, -area)
                    self.assertEqual(result.orientation, "clockwise")

    def test_degenerate_far_from_origin(self) -> None:
        """Collinear vertices stay degenerate at a large offset."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                result = polygon_area(
                    _move([(0.0, 0.0), (1.0, 1.0), (3.0, 3.0)], offset, offset)
                )
                self.assertEqual(result.signed_area, 0.0)
                self.assertEqual(result.orientation, "degenerate")

    def test_twelve_vertices_equal_the_exact_sum(self) -> None:
        """Twelve vertices give the exact rational shoelace sum at every offset."""
        rng = random.Random(3)
        base = [
            (rng.randrange(-4096, 4097) / 1024.0, rng.randrange(-4096, 4097) / 1024.0)
            for _ in range(12)
        ]
        for power in (0, 3, 10, 20, 26, 30, 40):
            for dx, dy in (
                (2.0**power, 0.0),
                (0.0, 2.0**power),
                (2.0**power, -(2.0**power)),
            ):
                with self.subTest(power=power, dx=dx, dy=dy):
                    moved = _move(base, dx, dy)
                    want = _exact_signed_area(moved)
                    self.assertEqual(want, _exact_signed_area(base))
                    result = polygon_area(moved)
                    self.assertEqual(result.signed_area, float(want))
                    self.assertEqual(result.area, abs(float(want)))

    def test_unit_scales(self) -> None:
        """Lengths in units 2^a and 2^b give the area multiplied by 2^(a+b)."""
        pairs = [
            (-531, -531),
            (-500, -500),
            (-500, 500),
            (0, 0),
            (500, -500),
            (500, 500),
            (531, -531),
            (600, -600),
            (-600, 600),
        ]
        for name, (shape, area) in SHAPES.items():
            for a, b in pairs:
                with self.subTest(shape=name, a=a, b=b):
                    moved = [(math.ldexp(p, a), math.ldexp(q, b)) for p, q in shape]
                    result = polygon_area(moved)
                    self.assertEqual(result.area, math.ldexp(area, a + b))
                    self.assertEqual(result.orientation, "counterclockwise")

    def test_unit_scales_with_an_offset(self) -> None:
        """A unit scale and an offset together give the exact area."""
        for a, b in ((-500, 500), (500, 500), (-500, -500)):
            for power in (20, 40):
                with self.subTest(a=a, b=b, power=power):
                    moved = [
                        (math.ldexp(p + 2.0**power, a), math.ldexp(q - 2.0**power, b))
                        for p, q in L_SHAPE
                    ]
                    self.assertEqual(polygon_area(moved).area, math.ldexp(6.0, a + b))

    def test_long_thin_triangle_whose_coordinate_products_overflow(self) -> None:
        """A thin triangle keeps its area when the products of its coordinates overflow.

        The vertices ``(0, 0)``, ``(L, L)`` and ``(L, L (1 - 2^-50))`` span
        ``L^2 = 2^(2a)``, beyond the double range for ``a >= 512``, while the
        signed area ``-L^2 2^-51`` is representable. It is clockwise.
        """
        for a in (512, 520, 530):
            with self.subTest(a=a):
                big = math.ldexp(1.0, a)
                thin = big - math.ldexp(1.0, a - 50)
                result = polygon_area([(0.0, 0.0), (big, big), (big, thin)])
                self.assertEqual(result.area, math.ldexp(1.0, 2 * a - 51))
                self.assertEqual(result.signed_area, -result.area)
                self.assertEqual(result.orientation, "clockwise")

    def test_area_beyond_the_double_range_is_refused(self) -> None:
        """An area above the largest double is refused with its reason."""
        for a, b in ((531, 531), (700, 700), (1000, 100)):
            with self.subTest(a=a, b=b):
                moved = [(math.ldexp(p, a), math.ldexp(q, b)) for p, q in RECTANGLE]
                with self.assertRaisesRegex(ValueError, "representable"):
                    polygon_area(moved)

    def test_coordinate_span_beyond_the_double_range_is_refused(self) -> None:
        """Vertices farther apart than the largest double raise with the same reason."""
        big = 1.5e308
        with self.assertRaisesRegex(ValueError, "representable"):
            polygon_area([(-big, 0.0), (big, 0.0), (0.0, 1.0)])


if __name__ == "__main__":
    unittest.main()
