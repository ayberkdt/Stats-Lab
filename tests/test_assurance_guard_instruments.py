"""Guards of the instrument models: rotation axes and distinct reading codes.

The rotation about an axis of any finite magnitude is the rotation about its
direction, so the checks are independent of the magnitude: ``R R' = I``,
``det R = 1`` and ``R a = a`` hold for axes from ``1e-300`` to ``1e300``, and
the matrix equals the closed form of the rotation about a coordinate axis
(``[[c, -s, 0], [s, c, 0], [0, 0, 1]]`` for ``z``), which is derived by hand
and does not use the routine.

The count of distinct codes is checked on readings built as
``offset + k * step`` for known integers ``k``: the number of distinct ``k`` is
the expected count whatever ``offset`` is.
"""

from __future__ import annotations

import math
import unittest

from uncertis.measurement.signal.instruments import (
    Quantizer,
    resolution_assessment,
    rotation_matrix,
)

Matrix = tuple[tuple[float, ...], ...]


def _matvec(
    m: tuple[tuple[float, ...], ...], v: tuple[float, ...]
) -> tuple[float, ...]:
    """Return ``m v`` for a 3 by 3 matrix.

    Args:
        m: Matrix rows.
        v: Vector.

    Returns:
        The product.

    """
    return tuple(math.fsum(a * b for a, b in zip(row, v, strict=True)) for row in m)


def _det(m: Matrix) -> float:
    """Return the determinant of a 3 by 3 matrix by cofactor expansion.

    Args:
        m: Matrix rows.

    Returns:
        The determinant.

    """
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


class RotationMatrixMagnitudeTests(unittest.TestCase):
    """The rotation depends on the direction of the axis only."""

    DIRECTIONS = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (1.0, 2.0, 3.0), (-0.3, 0.4, 0.5))
    MAGNITUDES = (1e-300, 1e-200, 1e-100, 1.0, 1e100, 1e155, 1e200, 1e300)

    def test_rotation_properties_over_magnitudes(self) -> None:
        """Orthogonality, unit determinant and a fixed axis hold at every magnitude."""
        for direction in self.DIRECTIONS:
            norm = math.sqrt(math.fsum(a * a for a in direction))
            unit = tuple(a / norm for a in direction)
            for mag in self.MAGNITUDES:
                for angle in (1.0, 2.5, -0.7):
                    with self.subTest(direction=direction, mag=mag, angle=angle):
                        r = rotation_matrix(tuple(a * mag for a in direction), angle)
                        for i in range(3):
                            for j in range(3):
                                dot = math.fsum(r[i][k] * r[j][k] for k in range(3))
                                self.assertAlmostEqual(dot, float(i == j), delta=1e-14)
                        self.assertAlmostEqual(_det(r), 1.0, delta=1e-14)
                        for got, want in zip(_matvec(r, unit), unit, strict=True):
                            self.assertAlmostEqual(got, want, delta=1e-14)

    def test_matches_closed_form_about_the_z_axis(self) -> None:
        """The matrix is ``[[c, -s, 0], [s, c, 0], [0, 0, 1]]`` for a ``z`` axis."""
        for mag in self.MAGNITUDES:
            for angle in (1.0, 2.5, -0.7):
                with self.subTest(mag=mag, angle=angle):
                    r = rotation_matrix((0.0, 0.0, mag), angle)
                    c, s = math.cos(angle), math.sin(angle)
                    want = ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))
                    for row, wrow in zip(r, want, strict=True):
                        for got, w in zip(row, wrow, strict=True):
                            self.assertAlmostEqual(got, w, delta=1e-15)

    def test_magnitude_does_not_change_the_matrix(self) -> None:
        """An axis scaled by any finite factor gives the matrix of its direction."""
        base = rotation_matrix((1.0, 2.0, 3.0), 1.3)
        for mag in self.MAGNITUDES:
            with self.subTest(mag=mag):
                r = rotation_matrix((1.0 * mag, 2.0 * mag, 3.0 * mag), 1.3)
                for row, brow in zip(r, base, strict=True):
                    for got, w in zip(row, brow, strict=True):
                        self.assertAlmostEqual(got, w, delta=1e-14)

    def test_non_finite_input_is_refused(self) -> None:
        """A NaN or infinite axis component or angle is refused by name."""
        nan, inf = math.nan, math.inf
        for axis in ((nan, 0.0, 1.0), (inf, 0.0, 0.0), (0.0, -inf, 1.0)):
            with self.subTest(axis=axis):
                with self.assertRaisesRegex(ValueError, "axis"):
                    rotation_matrix(axis, 1.0)
        for angle in (nan, inf, -inf):
            with self.subTest(angle=angle):
                with self.assertRaisesRegex(ValueError, "angle"):
                    rotation_matrix((0.0, 0.0, 1.0), angle)

    def test_zero_axis_and_wrong_length_are_refused(self) -> None:
        """The zero axis and an axis of the wrong length are still refused."""
        with self.assertRaisesRegex(ValueError, "non-zero"):
            rotation_matrix((0.0, 0.0, 0.0), 1.0)
        with self.assertRaisesRegex(ValueError, "three"):
            rotation_matrix((1.0, 0.0), 1.0)


class DistinctCodesTests(unittest.TestCase):
    """Readings one step apart are different codes whatever the grid offset."""

    def test_distinct_codes_follow_the_integer_codes(self) -> None:
        """``offset + k step`` has as many codes as distinct ``k`` at every offset."""
        codes = [0, 1, 2, 2, 5, 5, 5, -3]
        for step in (1.0, 0.25, 1e-3, 40.0):
            for offset in (0.0, 0.5, -0.5, 0.25, 0.3, 123.5, -7.75):
                with self.subTest(step=step, offset=offset):
                    readings = [offset * step + k * step for k in codes]
                    got = resolution_assessment(readings, step)
                    self.assertEqual(got.distinct_codes, len(set(codes)))
                    self.assertTrue(got.spans_codes)

    def test_half_integer_readings_are_three_codes(self) -> None:
        """``0.5, 1.5, 2.5`` with step 1 are three codes, not two."""
        got = resolution_assessment([0.5, 1.5, 2.5], 1.0)
        self.assertEqual(got.distinct_codes, 3)
        self.assertTrue(got.spans_codes)

    def test_readings_of_an_offset_quantizer(self) -> None:
        """Readings of ``Quantizer(1, offset=0.5)`` at codes 0, 1, 2 are three codes."""
        quantizer = Quantizer(1.0, offset=0.5)
        readings = [quantizer.value(k) for k in (0, 1, 2)]
        self.assertEqual(resolution_assessment(readings, 1.0).distinct_codes, 3)

    def test_repeated_readings_are_one_code(self) -> None:
        """Equal readings, and readings within rounding of each other, are one code."""
        got = resolution_assessment([1.5, 1.5, 1.5 + 1e-12, 1.5 - 1e-12], 1.0)
        self.assertEqual(got.distinct_codes, 1)
        self.assertFalse(got.spans_codes)
        self.assertIsNone(got.u_mean)

    def test_order_of_readings_does_not_matter(self) -> None:
        """Permuting the readings leaves the count unchanged."""
        readings = [2.5, 0.5, 1.5, 0.5, 2.5]
        self.assertEqual(resolution_assessment(readings, 1.0).distinct_codes, 3)
        self.assertEqual(resolution_assessment(readings[::-1], 1.0).distinct_codes, 3)

    def test_huge_readings_with_a_small_step(self) -> None:
        """Readings of 1e300 with a step of 1e-10 neither overflow nor merge."""
        got = resolution_assessment([1e300, 1e300, 2e300], 1e-10)
        self.assertEqual(got.distinct_codes, 2)
        self.assertFalse(got.spans_codes)
        self.assertAlmostEqual(got.mean / (4e300 / 3.0), 1.0, delta=1e-15)

    def test_spread_that_cannot_be_represented_is_refused(self) -> None:
        """A standard deviation above the largest float is refused by magnitude."""
        with self.assertRaisesRegex(ValueError, "magnitude"):
            resolution_assessment([-1.7e308, 1.7e308], 1.0, min_codes=2)

    def test_large_representable_spread_is_reported(self) -> None:
        """Readings of 1e200 give the standard deviation of the closed form."""
        got = resolution_assessment([-1e200, 0.0, 1e200], 1.0)
        self.assertEqual(got.distinct_codes, 3)
        self.assertAlmostEqual(got.u_mean / (1e200 / math.sqrt(3.0)), 1.0, delta=1e-14)


if __name__ == "__main__":
    unittest.main()
