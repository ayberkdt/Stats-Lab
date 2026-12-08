"""The inverse prediction of the quadratic gain model must not depend on the origin.

A full quadratic in ``x`` is a full quadratic in ``x - c``, so moving every
reference value by a constant ``c`` must move the estimate by ``c`` and leave
its covariance unchanged. The expected values come from an exact rational
solve of the normal equations of ``y = g t + c2 t^2 + b`` in ``t = x - c``
(``fractions.Fraction``), the root of the fitted parabola nearest the
references evaluated in 60 decimal digits, and the first-order covariance
``(phi' S phi + s0) / f'(x)^2`` with ``S = sigma_e^2 (X'X)^-1`` and
``sigma_e^2 = R'R / (n - 3)``, all formed from the data alone.

References:
    [EQ-MEAS-CAL-084]. The data are twelve references ``t = 0 .. 10, 12`` and
    readings near ``1.5 + 0.9 t + 0.02 t^2`` rounded to ``1/1024``.

"""

from __future__ import annotations

import dataclasses
import math
import unittest
from decimal import Decimal, localcontext
from fractions import Fraction

from uncertis.measurement.calibration.calibration_gain_quadratic import (
    quadratic_gain_fit,
    quadratic_gain_inverse_prediction,
)

T = tuple(float(v) for v in (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12))
Y = tuple(
    v / 1024.0
    for v in (
        1490,
        2475,
        3416,
        4475,
        5533,
        6695,
        7807,
        9028,
        10184,
        11463,
        12771,
        15517,
    )
)
TERMS = [(0, 0)]
READING = 7.0
READING_VARIANCE = 1e-4
ESTIMATE_TOLERANCE = 1e-9
COVARIANCE_TOLERANCE = 1e-5


def exact_inverse(reading: float, variance: float) -> tuple[Fraction, Fraction]:
    """Return the exact root nearest the references and the variance there.

    The normal equations of the quadratic in ``t`` are solved in rational
    arithmetic; the root of ``c2 t^2 + g t + b = reading`` nearest the middle of
    the references is taken from the quadratic formula in 60 decimal digits.

    Args:
        reading: The new reading.
        variance: Its variance.

    Returns:
        The root ``t*`` and the first-order variance of the estimate.

    References:
        [EQ-MEAS-CAL-084]. Closed form for a single quadratic.

    """
    n = len(T)
    rows = [[Fraction(t), Fraction(t) ** 2, Fraction(1)] for t in T]
    gram = [[sum(r[a] * r[b] for r in rows) for b in range(3)] for a in range(3)]
    inv = [[Fraction(int(a == b)) for b in range(3)] for a in range(3)]
    work = [row[:] for row in gram]
    for col in range(3):
        pivot = next(i for i in range(col, 3) if work[i][col] != 0)
        work[col], work[pivot] = work[pivot], work[col]
        inv[col], inv[pivot] = inv[pivot], inv[col]
        scale = work[col][col]
        work[col] = [v / scale for v in work[col]]
        inv[col] = [v / scale for v in inv[col]]
        for i in range(3):
            if i != col and work[i][col] != 0:
                f = work[i][col]
                work[i] = [a - f * b for a, b in zip(work[i], work[col], strict=True)]
                inv[i] = [a - f * b for a, b in zip(inv[i], inv[col], strict=True)]
    y = [Fraction(v) for v in Y]
    rhs = [sum(r[a] * v for r, v in zip(rows, y, strict=True)) for a in range(3)]
    g, c2, b = (sum(inv[a][k] * rhs[k] for k in range(3)) for a in range(3))
    resid = [v - (g * r[0] + c2 * r[1] + b) for r, v in zip(rows, y, strict=True)]
    sigma2 = sum(e * e for e in resid) / (n - 3)
    with localcontext() as ctx:
        ctx.prec = 60
        a2 = Decimal(c2.numerator) / Decimal(c2.denominator)
        a1 = Decimal(g.numerator) / Decimal(g.denominator)
        a0 = Decimal(b.numerator) / Decimal(b.denominator) - Decimal(reading)
        root = (-a1 + (a1 * a1 - 4 * a2 * a0).sqrt()) / (2 * a2)
    t_star = Fraction(root)
    phi = [t_star, t_star**2, Fraction(1)]
    slope = g + 2 * c2 * t_star
    quad = sum(phi[a] * sigma2 * inv[a][k] * phi[k] for a in range(3) for k in range(3))
    return t_star, (quad + Fraction(variance)) / slope**2


def relative(value: float, exact: Fraction) -> float:
    """Return ``|value - exact| / |exact|`` as a float.

    Args:
        value: The computed number.
        exact: The exact reference.

    Returns:
        The relative error.

    References:
        [EQ-MEAS-CAL-084]. No equation is evaluated.

    """
    return float(abs(Fraction(value) - exact) / abs(exact))


def moved(offset: float) -> tuple[float, ...]:
    """Return the reference values moved by an offset.

    Args:
        offset: The constant added to every reference value.

    Returns:
        The moved references.

    References:
        [EQ-MEAS-CAL-084]. No equation is evaluated.

    """
    return tuple(t + offset for t in T)


class DefaultStartTests(unittest.TestCase):
    """The default call finds the root among the references at every offset."""

    def test_default_start_is_the_root_nearest_the_references(self) -> None:
        """Offsets 0, +-2^10 and 2^5 give the unmoved estimate and covariance."""
        t_star, variance = exact_inverse(READING, READING_VARIANCE)
        for offset in (0.0, 2.0**5, 2.0**10, -(2.0**10)):
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit(moved(offset), Y, TERMS)
                inv = quadratic_gain_inverse_prediction(
                    fit, [READING], [[READING_VARIANCE]]
                )
                self.assertTrue(inv.converged, inv.reason)
                self.assertLess(relative(inv.x[0] - offset, t_star), ESTIMATE_TOLERANCE)
                self.assertLess(
                    relative(inv.covariance[0][0], variance), COVARIANCE_TOLERANCE
                )

    def test_wrong_branch_is_not_returned(self) -> None:
        """The estimate lies inside the range of the references, not on the far root."""
        for offset in (2.0**10, -(2.0**10)):
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit(moved(offset), Y, TERMS)
                inv = quadratic_gain_inverse_prediction(
                    fit, [READING], [[READING_VARIANCE]]
                )
                self.assertTrue(0.0 < inv.x[0] - offset < 12.0, inv.x[0] - offset)

    def test_other_readings_inside_the_range(self) -> None:
        """Readings from near the first to near the last reference are found."""
        for reading in (2.0, 4.5, 10.0, 15.0):
            t_star, variance = exact_inverse(reading, READING_VARIANCE)
            with self.subTest(reading=reading):
                fit = quadratic_gain_fit(moved(1024.0), Y, TERMS)
                inv = quadratic_gain_inverse_prediction(
                    fit, [reading], [[READING_VARIANCE]]
                )
                self.assertTrue(inv.converged, inv.reason)
                self.assertLess(relative(inv.x[0] - 1024.0, t_star), ESTIMATE_TOLERANCE)
                self.assertLess(
                    relative(inv.covariance[0][0], variance), COVARIANCE_TOLERANCE
                )

    def test_explicit_start_is_used_as_given(self) -> None:
        """A start near the root still reaches the same root at an offset."""
        t_star, _ = exact_inverse(READING, READING_VARIANCE)
        fit = quadratic_gain_fit(moved(1024.0), Y, TERMS)
        inv = quadratic_gain_inverse_prediction(
            fit, [READING], [[READING_VARIANCE]], start=[1024.0 + 5.0]
        )
        self.assertLess(relative(inv.x[0] - 1024.0, t_star), ESTIMATE_TOLERANCE)

    def test_fit_records_the_centre_of_the_references(self) -> None:
        """The fit carries the mid-range of its references."""
        fit = quadratic_gain_fit(moved(1024.0), Y, TERMS)
        self.assertEqual(fit.centre, (1024.0 + 6.0,))

    def test_fit_without_a_centre_keeps_the_linear_start(self) -> None:
        """A fit built by hand, without a centre, still converges at offset zero."""
        t_star, variance = exact_inverse(READING, READING_VARIANCE)
        fit = dataclasses.replace(quadratic_gain_fit(T, Y, TERMS), centre=())
        inv = quadratic_gain_inverse_prediction(fit, [READING], [[READING_VARIANCE]])
        self.assertTrue(inv.converged, inv.reason)
        self.assertLess(relative(inv.x[0], t_star), ESTIMATE_TOLERANCE)
        self.assertLess(relative(inv.covariance[0][0], variance), COVARIANCE_TOLERANCE)

    def test_existing_fields_are_unchanged(self) -> None:
        """The coefficients and covariance are the same with and without the centre."""
        fit = quadratic_gain_fit(moved(1024.0), Y, TERMS)
        bare = dataclasses.replace(fit, centre=())
        self.assertEqual(fit.coefficients, bare.coefficients)
        self.assertEqual(fit.covariance, bare.covariance)
        self.assertTrue(math.isfinite(fit.offset[0]))


if __name__ == "__main__":
    unittest.main()
