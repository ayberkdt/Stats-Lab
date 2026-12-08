"""The dispersion ellipse follows the unit of its data and fails only where it must.

The expected values come from exact rational arithmetic on a sample of
multiples of 1/1024. The covariance entries are formed with
``fractions.Fraction``; the eigenvalues follow the closed form
``(sxx + syy) / 2 +- sqrt(((sxx - syy) / 2)^2 + sxy^2)`` and the semi-axes
are ``k sqrt(lambda)``. Multiplying the sample by ``s`` multiplies the centre
and the semi-axes by ``s`` and leaves the angle, the correlation and the
fraction of points inside unchanged, so the unit-scale reference is scaled by
the same exact power of two.

References:
    [REF-CURTIS-2014]. The ellipse is the level set of the Mahalanobis form
    with ``k^2 = -2 ln(1 - coverage)``.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.engineering.aerospace.ascent import dispersion_ellipse

X = [Fraction(k, 1024) for k in (1030, 2057, 3011, 4096, 5130, 6001, 7210, 8190, 2500)]
Y = [Fraction(k, 1024) for k in (3100, 1000, 5150, 4010, 2300, 5950, 3400, 9100, 4000)]
COVERAGE = 0.9


def reference(
    xs: list[Fraction], ys: list[Fraction], coverage: float
) -> tuple[tuple[float, float], tuple[float, float], float, float, float]:
    """Return centre, semi-axes, angle, correlation and coverage fraction.

    References:
        [REF-CURTIS-2014]. Exact sample covariance and its eigen-decomposition.

    """
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((a - mx) ** 2 for a in xs) / (n - 1)
    syy = sum((b - my) ** 2 for b in ys) / (n - 1)
    sxy = sum((a - mx) * (b - my) for a, b in zip(xs, ys, strict=True)) / (n - 1)
    k2 = -2.0 * math.log1p(-coverage)
    spread = math.sqrt(float(((sxx - syy) / 2) ** 2 + sxy * sxy))
    half = float((sxx + syy) / 2)
    k = math.sqrt(k2)
    det = sxx * syy - sxy * sxy
    inside = sum(
        1
        for a, b in zip(xs, ys, strict=True)
        if (syy * (a - mx) ** 2 - 2 * sxy * (a - mx) * (b - my) + sxx * (b - my) ** 2)
        / det
        <= Fraction(k2)
    )
    return (
        (float(mx), float(my)),
        (k * math.sqrt(half + spread), k * math.sqrt(half - spread)),
        0.5 * math.atan2(float(2 * sxy), float(sxx - syy)),
        float(sxy) / math.sqrt(float(sxx * syy)),
        inside / n,
    )


class DispersionEllipseScaleTest(unittest.TestCase):
    """The ellipse of data in any representable unit matches the exact reference."""

    def check(self, exponent: int) -> None:
        """Compare the ellipse of the sample at ``2**exponent`` with the reference."""
        scale = Fraction(2) ** exponent
        got = dispersion_ellipse(
            [float(v * scale) for v in X],
            [float(v * scale) for v in Y],
            coverage=COVERAGE,
        )
        centre, axes, angle, corr, frac = reference(X, Y, COVERAGE)
        for g, want in zip(got.center, centre, strict=True):
            self.assertAlmostEqual(g / (want * float(scale)), 1.0, delta=1e-12)
        for g, want in zip(got.semi_axes, axes, strict=True):
            self.assertAlmostEqual(g / (want * float(scale)), 1.0, delta=1e-11)
        self.assertAlmostEqual(got.angle, angle, delta=1e-12)
        self.assertAlmostEqual(got.correlation, corr, delta=1e-12)
        self.assertEqual(got.empirical_coverage, frac)

    def test_ordinary_magnitude_matches_exact_reference(self) -> None:
        """Data of size one agree with the exact reference."""
        self.check(0)

    def test_large_units(self) -> None:
        """Data near 1e100, 1e150 and 1e300 keep their ellipse."""
        for exponent in (332, 500, 980):
            with self.subTest(exponent=exponent):
                self.check(exponent)

    def test_small_units(self) -> None:
        """Data near 1e-100, 1e-150 and 1e-290 keep their ellipse."""
        for exponent in (-332, -500, -960):
            with self.subTest(exponent=exponent):
                self.check(exponent)

    def test_power_of_two_scaling_is_bitwise_exact(self) -> None:
        """Scaling by an exact power of two inside the safe range changes no bit."""
        base = dispersion_ellipse([float(v) for v in X], [float(v) for v in Y])
        for exponent in (-40, 40):
            with self.subTest(exponent=exponent):
                s = 2.0**exponent
                got = dispersion_ellipse(
                    [float(v) * s for v in X], [float(v) * s for v in Y]
                )
                self.assertEqual(got.angle, base.angle)
                self.assertEqual(got.correlation, base.correlation)
                self.assertEqual(got.center, tuple(c * s for c in base.center))
                self.assertEqual(got.semi_axes, tuple(a * s for a in base.semi_axes))

    def test_small_spread_on_large_offset(self) -> None:
        """A spread of 2**658 on a level of 2**700 keeps its ellipse.

        The mean of nine such values is rounded to one unit of 2**648, about
        1e-3 of the spread, which moves the variance by about 1e-6 relative;
        the semi-axes, square roots of it, are compared to 1e-7.
        """
        offset = 2.0**700
        xs = [offset + float(v) * 2.0**658 for v in X]
        ys = [offset + float(v) * 2.0**658 for v in Y]
        got = dispersion_ellipse(xs, ys, coverage=COVERAGE)
        axes = reference(X, Y, COVERAGE)[1]
        for g, want in zip(got.semi_axes, axes, strict=True):
            self.assertAlmostEqual(g / (want * 2.0**658), 1.0, delta=1e-7)

    def test_semi_axis_beyond_double_names_the_quantity(self) -> None:
        """A semi-axis that is not a finite double is a ValueError naming it."""
        big = 1.7e308
        xs = [-big, big, 0.0, big / 2]
        ys = [big, -big / 3, 0.0, big / 2]
        with self.assertRaisesRegex(ValueError, "semi-axis"):
            dispersion_ellipse(xs, ys)

    def test_singular_sample_still_refused(self) -> None:
        """Collinear points in any unit are still singular."""
        for exponent in (0, 332, -332):
            with self.subTest(exponent=exponent):
                s = 2.0**exponent
                xs = [1.0 * s, 2.0 * s, 3.0 * s, 4.0 * s]
                with self.assertRaisesRegex(ValueError, "singular"):
                    dispersion_ellipse(xs, [2.0 * v for v in xs])

    def test_constant_coordinate_still_refused(self) -> None:
        """A constant coordinate is singular in a tiny unit, not underflowed."""
        with self.assertRaisesRegex(ValueError, "singular"):
            dispersion_ellipse([1e-300] * 4, [1e-300, 2e-300, 3e-300, 5e-300])


if __name__ == "__main__":
    unittest.main()
