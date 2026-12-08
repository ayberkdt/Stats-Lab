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
COVARIANCE_TOLERANCE = 1e-12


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

    def test_reading_far_above_the_references_takes_the_near_root(self) -> None:
        """A reading well beyond the last reference reaches the root above them.

        The fitted parabola reaches 100 near ``t = 51.2`` and again near
        ``t = -96.2``; the start must lead to the first, at every offset.
        """
        t_star, variance = exact_inverse(100.0, READING_VARIANCE)
        for offset in (0.0, 2.0**10, -(2.0**10), 2.0**30):
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit(moved(offset), Y, TERMS)
                inv = quadratic_gain_inverse_prediction(
                    fit, [100.0], [[READING_VARIANCE]]
                )
                self.assertTrue(inv.converged, inv.reason)
                error = abs(Fraction(inv.x[0]) - Fraction(offset) - t_star)
                self.assertLessEqual(error, max(math.ulp(offset), 1e-10))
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

    def test_start_at_the_centre_without_the_centred_model(self) -> None:
        """With the centre but no centred model the start is still among them."""
        t_star, variance = exact_inverse(READING, READING_VARIANCE)
        for offset in (2.0**5, 2.0**10, -(2.0**10)):
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit(moved(offset), Y, TERMS)
                fit = dataclasses.replace(fit, centred=None)
                inv = quadratic_gain_inverse_prediction(
                    fit, [READING], [[READING_VARIANCE]]
                )
                self.assertTrue(inv.converged, inv.reason)
                self.assertLess(relative(inv.x[0] - offset, t_star), ESTIMATE_TOLERANCE)
                self.assertLess(relative(inv.covariance[0][0], variance), 1e-4)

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


class FarFromZeroTests(unittest.TestCase):
    """References far from zero give the unmoved covariance and a finite answer."""

    OFFSETS = (2.0**16, 2.0**20, 2.0**26, 2.0**30, 2.0**40, -(2.0**40))

    def check(self, offset: float, start: list[float] | None) -> None:
        """Compare one call at an offset with the exact unmoved answer.

        Args:
            offset: The constant added to the references.
            start: The starting vector or ``None`` for the default.

        References:
            [EQ-MEAS-CAL-084]. Exact values from :func:`exact_inverse`.

        """
        t_star, variance = exact_inverse(READING, READING_VARIANCE)
        fit = quadratic_gain_fit(moved(offset), Y, TERMS)
        inv = quadratic_gain_inverse_prediction(
            fit, [READING], [[READING_VARIANCE]], start=start
        )
        self.assertTrue(inv.converged, inv.reason)
        spacing = max(math.ulp(offset), 1e-11)
        error = abs(Fraction(inv.x[0]) - Fraction(offset) - t_star)
        self.assertLessEqual(error, spacing)
        self.assertLess(relative(inv.covariance[0][0], variance), COVARIANCE_TOLERANCE)

    def test_default_start(self) -> None:
        """The default call returns the estimate to a spacing and the covariance."""
        for offset in self.OFFSETS:
            with self.subTest(offset=offset):
                self.check(offset, None)

    def test_start_near_the_root(self) -> None:
        """A start given near the root gives the same answer at every offset."""
        for offset in self.OFFSETS:
            with self.subTest(offset=offset):
                self.check(offset, [offset + 5.0])

    def test_no_bare_domain_error(self) -> None:
        """No offset in the range raises, and the covariance is a positive number."""
        for offset in self.OFFSETS:
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit(moved(offset), Y, TERMS)
                inv = quadratic_gain_inverse_prediction(
                    fit, [READING], [[READING_VARIANCE]], start=[offset + 5.0]
                )
                self.assertGreater(inv.covariance[0][0], 0.0)

    def test_parameter_jacobian_is_with_respect_to_the_stacked_coefficients(
        self,
    ) -> None:
        """The reported Jacobian is ``-phi(x) / f'(x)`` for ``(x, x^2, 1)``."""
        for offset in (0.0, 2.0**10, 2.0**20):
            with self.subTest(offset=offset):
                fit = quadratic_gain_fit(moved(offset), Y, TERMS)
                inv = quadratic_gain_inverse_prediction(
                    fit, [READING], [[READING_VARIANCE]]
                )
                x = inv.x[0]
                slope = fit.jacobian([x])[0][0]
                expected = (-x / slope, -x * x / slope, -1.0 / slope)
                for got, want in zip(inv.parameter_jacobian[0], expected, strict=True):
                    self.assertAlmostEqual(got / want, 1.0, delta=1e-7)

    def test_centred_model_is_the_model_of_the_unmoved_references(self) -> None:
        """The centred part of a moved fit predicts like the unmoved fit."""
        unmoved = quadratic_gain_fit(T, Y, TERMS)
        for offset in (2.0**20, 2.0**40):
            fit = quadratic_gain_fit(moved(offset), Y, TERMS)
            self.assertIsNotNone(fit.centred)
            for t in (0.0, 5.0, 12.0):
                with self.subTest(offset=offset, t=t):
                    got = fit.centred.predict([t - 6.0])[0]  # type: ignore[union-attr]
                    self.assertAlmostEqual(got, unmoved.predict([t])[0], delta=1e-9)

    def test_replaced_coefficients_are_not_overridden_by_the_centred_part(
        self,
    ) -> None:
        """A fit whose offset was replaced is inverted with the new offset."""
        fit = quadratic_gain_fit(T, Y, TERMS)
        shifted = dataclasses.replace(fit, offset=(fit.offset[0] + 0.5,))
        plain = dataclasses.replace(shifted, centred=None)
        got = quadratic_gain_inverse_prediction(shifted, [READING], [[1e-4]])
        want = quadratic_gain_inverse_prediction(plain, [READING], [[1e-4]])
        self.assertEqual(got.x, want.x)
        t_star, _ = exact_inverse(READING, READING_VARIANCE)
        self.assertGreater(abs(got.x[0] - float(t_star)), 0.1)

    def test_small_replacement_far_from_zero_is_not_overridden(self) -> None:
        """A gain changed by one part in ``1e9`` at ``2**20`` is the one inverted."""
        fit = quadratic_gain_fit(moved(2.0**20), Y, TERMS)
        changed = dataclasses.replace(fit, gain=((fit.gain[0][0] * (1.0 + 1e-9),),))
        plain = dataclasses.replace(changed, centred=None)
        start = [2.0**20 + 5.0]
        got = quadratic_gain_inverse_prediction(
            changed, [READING], [[1e-4]], start=start
        )
        want = quadratic_gain_inverse_prediction(
            plain, [READING], [[1e-4]], start=start
        )
        self.assertEqual(got.x, want.x)
        self.assertEqual(got.converged, want.converged)

    def test_replaced_covariance_is_the_one_propagated(self) -> None:
        """Doubling the coefficient covariance doubles its part of the result."""
        fit = quadratic_gain_fit(T, Y, TERMS)
        doubled = dataclasses.replace(
            fit, covariance=tuple(tuple(2.0 * v for v in row) for row in fit.covariance)
        )
        base = quadratic_gain_inverse_prediction(fit, [READING], [[0.0]])
        got = quadratic_gain_inverse_prediction(doubled, [READING], [[0.0]])
        self.assertAlmostEqual(
            got.covariance[0][0] / base.covariance[0][0], 2.0, delta=1e-9
        )

    def test_fit_without_a_source_is_handled_about_zero(self) -> None:
        """A centred part with no record of its coefficients is not used."""
        fit = quadratic_gain_fit(T, Y, TERMS)
        loose = dataclasses.replace(
            fit, centred_source=None, offset=(fit.offset[0] + 0.5,)
        )
        plain = dataclasses.replace(loose, centred=None)
        got = quadratic_gain_inverse_prediction(loose, [READING], [[1e-4]])
        want = quadratic_gain_inverse_prediction(plain, [READING], [[1e-4]])
        self.assertEqual(got.x, want.x)

    def test_fit_without_the_centred_model_is_handled_as_before(self) -> None:
        """A fit with no centred part inverts at offset zero as the unmoved fit."""
        t_star, variance = exact_inverse(READING, READING_VARIANCE)
        fit = dataclasses.replace(quadratic_gain_fit(T, Y, TERMS), centred=None)
        inv = quadratic_gain_inverse_prediction(fit, [READING], [[READING_VARIANCE]])
        self.assertTrue(inv.converged, inv.reason)
        self.assertLess(relative(inv.x[0], t_star), ESTIMATE_TOLERANCE)
        self.assertLess(relative(inv.covariance[0][0], variance), 1e-5)


if __name__ == "__main__":
    unittest.main()
