"""Inverse prediction from a straight line whose references lie far from zero.

A calibration line fitted to references near ``2**30`` has a covariance of
slope and intercept whose entries are of the size of the offset; propagating
it through the gradient of the inverse prediction subtracts large numbers and
returns a wrong standard uncertainty without an error. The fit now also
carries the value of the line at a reference-like abscissa (``centre``) and
the covariance of the slope and of that value, and ``inverse_prediction``
accepts the abscissa through its keyword ``centre``. A call that still passes
the uncentred coefficients and cannot resolve its answer is refused.

Every expected value comes from exact rational arithmetic
(:class:`fractions.Fraction`): the least-squares line, the residual
variance, the covariance at the centre and the first-order variance of the
inverse prediction are computed from the data with no floating-point
rounding. The references are integers shifted by powers of two and the
indications are multiples of ``2**-10``, so the moved data are exact doubles.
"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.calibration.calibration import (
    deming_line,
    inverse_prediction,
    ols_line,
    york_line,
)

NUMERATORS = (325, 888, 1659, 2363, 3115, 3717, 4484, 5184, 5884, 6613, 7347, 8075)
REFERENCES = tuple(float(i) for i in (*range(11), 12))
INDICATIONS = tuple(v / 1024 for v in NUMERATORS)
OFFSETS = (0.0, 2.0**20, 2.0**30, 2.0**40, -(2.0**40))
NEW_INDICATION = 3.5
U_NEW = 0.1


def moved(offset: float) -> tuple[float, ...]:
    """Return the references shifted by an exactly representable offset.

    Args:
        offset: Power of two (or zero) added to every reference.

    Returns:
        The shifted references.

    """
    return tuple(v + offset for v in REFERENCES)


def exact_weighted_line(
    xs: tuple[float, ...],
    zs: tuple[float, ...],
    weights: tuple[Fraction, ...],
    scale: Fraction | None,
) -> tuple[Fraction, Fraction, Fraction, Fraction, Fraction]:
    """Return the exact weighted least-squares line and its centred moments.

    Args:
        xs: Reference values.
        zs: Indications.
        weights: Positive weights.
        scale: Residual variance factor, or ``None`` for ordinary least squares
            (unit weights, residual variance estimated from the data).

    Returns:
        ``(slope, mean_x, mean_z, var_slope, var_mean)`` where ``var_slope`` is
        the variance of the slope and ``var_mean`` that of the fitted value at
        the weighted mean of the references, both for the given convention.

    """
    sw = sum(weights)
    mx = sum(w * Fraction(x) for w, x in zip(weights, xs, strict=True)) / sw
    mz = sum(w * Fraction(z) for w, z in zip(weights, zs, strict=True)) / sw
    sxx = sum(w * (Fraction(x) - mx) ** 2 for w, x in zip(weights, xs, strict=True))
    sxz = sum(
        w * (Fraction(x) - mx) * (Fraction(z) - mz)
        for w, x, z in zip(weights, xs, zs, strict=True)
    )
    slope = sxz / sxx
    if scale is None:
        rss = sum(
            (Fraction(z) - mz - slope * (Fraction(x) - mx)) ** 2
            for x, z in zip(xs, zs, strict=True)
        )
        s2 = rss / (len(xs) - 2)
        return slope, mx, mz, s2 / sxx, s2 / len(xs)
    return slope, mx, mz, scale / sxx, scale / sw


def exact_centred(
    line: tuple[Fraction, Fraction, Fraction, Fraction, Fraction], centre: float
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Return the line value at ``centre`` and the covariance of ``(a, f)``.

    Args:
        line: Output of :func:`exact_weighted_line`.
        centre: Abscissa at which the value of the line is wanted.

    Returns:
        ``(value, var_slope, cov, var_value)`` with ``value = z_mean + a (c -
        x_mean)``, ``cov = (c - x_mean) var_slope`` and ``var_value = var_mean
        + (c - x_mean)^2 var_slope``.

    """
    slope, mx, mz, va, vm = line
    d = Fraction(centre) - mx
    return mz + slope * d, va, d * va, vm + d * d * va


def exact_inverse_variance(
    slope: Fraction,
    value: Fraction,
    cov: tuple[Fraction, Fraction, Fraction],
    z: float,
    u_z: float,
) -> Fraction:
    """Return the exact first-order variance of ``x = c + (z - f) / a``.

    Args:
        slope: Exact slope.
        value: Exact value of the line at the centre.
        cov: ``(var_slope, cov, var_value)``.
        z: New indication.
        u_z: Standard uncertainty of the new indication.

    Returns:
        The variance from the gradient ``(-(z - f)/a^2, -1/a)`` of the
        coefficients and ``1/a`` of the new indication.

    """
    va, cab, vf = cov
    ga = -(Fraction(z) - value) / slope**2
    gf = -1 / slope
    return (
        (Fraction(u_z) / slope) ** 2 + ga * ga * va + 2 * ga * gf * cab + gf * gf * vf
    )


def exact_estimate(
    slope: Fraction, value: Fraction, centre: float, z: float
) -> Fraction:
    """Return the exact estimate ``centre + (z - value) / slope``.

    Args:
        slope: Exact slope.
        value: Exact value of the line at ``centre``.
        centre: Abscissa of the value.
        z: New indication.

    Returns:
        The estimate.

    """
    return Fraction(centre) + (Fraction(z) - value) / slope


def relative(value: float, reference: Fraction) -> float:
    """Return ``value / reference - 1`` as a float.

    Args:
        value: Computed number.
        reference: Exact number.

    Returns:
        The relative difference.

    """
    return float(Fraction(value) / reference - 1)


class OrdinaryLeastSquaresCentredTests(unittest.TestCase):
    """The ordinary fit and the inverse prediction through its centred fields."""

    def test_fields_match_exact_values_at_every_offset(self) -> None:
        """The centred fields equal the exact line value and covariance."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                xs = moved(offset)
                fit = ols_line(xs, INDICATIONS)
                line = exact_weighted_line(xs, INDICATIONS, (Fraction(1),) * 12, None)
                value, va, cab, vf = exact_centred(line, fit.centre)
                self.assertLess(abs(fit.centre - sum(xs) / 12), 12.0)
                self.assertLess(abs(relative(fit.slope, line[0])), 1e-12)
                self.assertLess(abs(relative(fit.centred_intercept, value)), 1e-12)
                cov = fit.centred_covariance
                self.assertLess(abs(relative(cov[0][0], va)), 1e-12)
                self.assertLess(abs(relative(cov[1][1], vf)), 1e-12)
                self.assertLess(abs(float(Fraction(cov[0][1]) - cab)), 1e-12)
                self.assertEqual(cov[0][1], cov[1][0])

    def test_centred_call_gives_offset_free_uncertainty(self) -> None:
        """Estimate minus offset and uncertainty do not depend on the offset."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                xs = moved(offset)
                fit = ols_line(xs, INDICATIONS)
                line = exact_weighted_line(xs, INDICATIONS, (Fraction(1),) * 12, None)
                value, va, cab, vf = exact_centred(line, fit.centre)
                result = inverse_prediction(
                    fit.slope,
                    fit.centred_intercept,
                    fit.centred_covariance,
                    NEW_INDICATION,
                    U_NEW,
                    centre=fit.centre,
                )
                variance = exact_inverse_variance(
                    line[0], value, (va, cab, vf), NEW_INDICATION, U_NEW
                )
                want = exact_estimate(line[0], value, fit.centre, NEW_INDICATION)
                self.assertLessEqual(
                    abs(Fraction(result.x) - want), Fraction(math.ulp(result.x))
                )
                self.assertLess(abs(relative(result.u_first_order**2, variance)), 1e-9)

    def test_unmoved_value_is_the_one_of_the_offset_fits(self) -> None:
        """The uncertainty at every offset equals the unmoved uncertainty."""
        base = ols_line(REFERENCES, INDICATIONS)
        want = inverse_prediction(
            base.slope, base.intercept, base.covariance, NEW_INDICATION, U_NEW
        ).u_first_order
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                fit = ols_line(moved(offset), INDICATIONS)
                got = inverse_prediction(
                    fit.slope,
                    fit.centred_intercept,
                    fit.centred_covariance,
                    NEW_INDICATION,
                    U_NEW,
                    centre=fit.centre,
                ).u_first_order
                self.assertLess(abs(got / want - 1.0), 1e-9)

    def test_uncentred_call_is_refused_far_from_zero(self) -> None:
        """Coefficients at zero that cannot resolve the answer are refused."""
        for offset in (2.0**22, 2.0**24, 2.0**26, 2.0**30, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                fit = ols_line(moved(offset), INDICATIONS)
                with self.assertRaisesRegex(ValueError, r"(?s)cancel.*centre"):
                    inverse_prediction(
                        fit.slope,
                        fit.intercept,
                        fit.covariance,
                        NEW_INDICATION,
                        U_NEW,
                    )

    def test_uncentred_call_is_refused_with_a_centre_too(self) -> None:
        """The refusal also applies when a centre is given with zero-based data."""
        fit = ols_line(moved(2.0**40), INDICATIONS)
        with self.assertRaisesRegex(ValueError, "cancel"):
            inverse_prediction(
                fit.slope,
                fit.intercept,
                fit.covariance,
                NEW_INDICATION,
                U_NEW,
                centre=0.5,
            )

    def test_uncentred_call_that_still_resolves_is_answered(self) -> None:
        """At an offset of ``2**20`` the plain call keeps about seven digits."""
        xs = moved(2.0**20)
        fit = ols_line(xs, INDICATIONS)
        line = exact_weighted_line(xs, INDICATIONS, (Fraction(1),) * 12, None)
        value, va, cab, vf = exact_centred(line, 0.0)
        variance = exact_inverse_variance(
            line[0], value, (va, cab, vf), NEW_INDICATION, U_NEW
        )
        result = inverse_prediction(
            fit.slope, fit.intercept, fit.covariance, NEW_INDICATION, U_NEW
        )
        self.assertLess(abs(relative(result.u_first_order**2, variance)), 1e-6)

    def test_monte_carlo_uses_the_centred_quantities(self) -> None:
        """Seeded draws at large offsets equal the draws of the unmoved fit."""
        base = ols_line(REFERENCES, INDICATIONS)
        want = inverse_prediction(
            base.slope,
            base.intercept,
            base.covariance,
            NEW_INDICATION,
            U_NEW,
            monte_carlo_draws=2000,
            seed=11,
        )
        for offset in (2.0**30, 2.0**50):
            with self.subTest(offset=offset):
                fit = ols_line(moved(offset), INDICATIONS)
                got = inverse_prediction(
                    fit.slope,
                    fit.centred_intercept,
                    fit.centred_covariance,
                    NEW_INDICATION,
                    U_NEW,
                    centre=fit.centre,
                    monte_carlo_draws=2000,
                    seed=11,
                )
                assert want.u_monte_carlo is not None
                assert got.u_monte_carlo is not None
                self.assertLess(abs(got.u_monte_carlo / want.u_monte_carlo - 1.0), 1e-7)
                self.assertLess(abs(got.u_first_order / want.u_first_order - 1.0), 1e-9)


class DemingCentredTests(unittest.TestCase):
    """The Deming fit has no covariance but carries the centred line value."""

    def test_centred_value_lies_on_the_exact_line(self) -> None:
        """The value at ``centre`` equals the line through the exact means."""
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                xs = moved(offset)
                fit = deming_line(xs, INDICATIONS, 2.0)
                mx = Fraction(sum(Fraction(x) for x in xs), 12)
                mz = Fraction(sum(Fraction(z) for z in INDICATIONS), 12)
                want = mz + Fraction(fit.slope) * (Fraction(fit.centre) - mx)
                self.assertIsNone(fit.centred_covariance)
                self.assertLess(
                    abs(float(Fraction(fit.centred_intercept) - want)), 1e-12
                )

    def test_slope_does_not_depend_on_the_offset(self) -> None:
        """The slope at every offset equals the unmoved slope."""
        base = deming_line(REFERENCES, INDICATIONS, 2.0).slope
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                got = deming_line(moved(offset), INDICATIONS, 2.0).slope
                self.assertLess(abs(got / base - 1.0), 1e-12)


class YorkCentredTests(unittest.TestCase):
    """The York fit carries the centred line value and covariance."""

    uz = tuple(Fraction(1, 2 ** (3 - i % 3)) for i in range(12))

    def test_fields_match_exact_weighted_least_squares(self) -> None:
        """With exact references the York line is weighted least squares."""
        weights = tuple(1 / (u * u) for u in self.uz)
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                xs = moved(offset)
                fit = york_line(
                    xs, INDICATIONS, [0.0] * 12, [float(u) for u in self.uz]
                )
                line = exact_weighted_line(xs, INDICATIONS, weights, Fraction(1))
                value, va, cab, vf = exact_centred(line, fit.centre)
                self.assertLess(abs(fit.centre - sum(xs) / 12), 12.0)
                self.assertLess(abs(relative(fit.slope, line[0])), 1e-12)
                self.assertLess(abs(relative(fit.centred_intercept, value)), 1e-12)
                cov = fit.centred_covariance
                self.assertLess(abs(relative(cov[0][0], va)), 1e-12)
                self.assertLess(abs(relative(cov[1][1], vf)), 1e-12)
                self.assertLess(abs(float(Fraction(cov[0][1]) - cab)), 1e-12)

    def test_inverse_prediction_is_offset_free(self) -> None:
        """Both uncertainties of the references leave the answer offset free."""
        ux = [0.0625 + 0.015625 * (i % 4) for i in range(12)]
        uz = [float(u) for u in self.uz]
        base = york_line(REFERENCES, INDICATIONS, ux, uz, 0.25)
        base_inv = inverse_prediction(
            base.slope,
            base.centred_intercept,
            base.centred_covariance,
            NEW_INDICATION,
            U_NEW,
            centre=base.centre,
        )
        for offset in OFFSETS:
            with self.subTest(offset=offset):
                fit = york_line(moved(offset), INDICATIONS, ux, uz, 0.25)
                inv = inverse_prediction(
                    fit.slope,
                    fit.centred_intercept,
                    fit.centred_covariance,
                    NEW_INDICATION,
                    U_NEW,
                    centre=fit.centre,
                )
                self.assertLess(
                    abs(inv.u_first_order / base_inv.u_first_order - 1), 1e-8
                )
                self.assertLessEqual(
                    abs(inv.x - offset - base_inv.x), 2.0 * math.ulp(inv.x)
                )

    def test_uncentred_call_is_refused_far_from_zero(self) -> None:
        """The uncentred York coefficients at ``2**30`` are refused."""
        fit = york_line(moved(2.0**30), INDICATIONS, [0.125] * 12, [0.25] * 12)
        with self.assertRaisesRegex(ValueError, "cancel"):
            inverse_prediction(
                fit.slope, fit.intercept, fit.covariance, NEW_INDICATION, U_NEW
            )


class OrdinaryMagnitudeTests(unittest.TestCase):
    """The default ``centre`` leaves ordinary calls as they were."""

    covariance = ((0.01, -0.002), (-0.002, 0.04))

    def test_pinned_value_at_the_default_centre(self) -> None:
        """Hand case: ``x = 3`` and ``var = 0.0625 + 0.01 + 0.0225 - 0.003``."""
        result = inverse_prediction(2.0, 1.0, self.covariance, 7.0, 0.5)
        self.assertEqual(result.x, 3.0)
        self.assertEqual(result.gradient, (0.5, -0.5, -1.5))
        variance = Fraction(0.25) * Fraction(0.25) + Fraction(0.25) * Fraction(0.04)
        variance += Fraction(2.25) * Fraction(0.01)
        variance += 2 * Fraction(-1.5) * Fraction(-0.5) * Fraction(-0.002)
        self.assertLess(abs(relative(result.u_first_order**2, variance)), 1e-14)

    def test_explicit_zero_centre_is_the_default(self) -> None:
        """Passing ``centre=0.0`` returns the same numbers as omitting it."""
        plain = inverse_prediction(2.0, 1.0, self.covariance, 7.0, 0.5)
        explicit = inverse_prediction(2.0, 1.0, self.covariance, 7.0, 0.5, centre=0.0)
        self.assertEqual(plain.x, explicit.x)
        self.assertEqual(plain.u_first_order, explicit.u_first_order)
        self.assertEqual(plain.gradient, explicit.gradient)

    def test_centre_moves_the_estimate_only(self) -> None:
        """A centre of ten adds ten to the estimate and leaves ``u`` as it was."""
        plain = inverse_prediction(2.0, 1.0, self.covariance, 7.0, 0.5)
        shifted = inverse_prediction(2.0, 1.0, self.covariance, 7.0, 0.5, centre=10.0)
        self.assertEqual(shifted.x, 13.0)
        self.assertEqual(shifted.u_first_order, plain.u_first_order)

    def test_default_centre_keeps_the_sign_of_a_zero_estimate(self) -> None:
        """A zero estimate from a negative slope is still ``-0.0`` as before."""
        result = inverse_prediction(-2.0, 1.0, self.covariance, 1.0, 0.5)
        self.assertEqual(math.copysign(1.0, result.x), -1.0)

    def test_zero_coefficient_covariance_is_answered(self) -> None:
        """Exact coefficients leave nothing to cancel: ``u = u_z / |a|``."""
        zero = ((0.0, 0.0), (0.0, 0.0))
        result = inverse_prediction(2.0, 1.0, zero, 7.0, 0.5, centre=1e12)
        self.assertEqual(result.u_first_order, 0.25)

    def test_ordinary_fits_agree_with_exact_variance(self) -> None:
        """At offsets of zero and ``2**10`` the plain call matches exact values."""
        for offset in (0.0, 2.0**10):
            with self.subTest(offset=offset):
                xs = moved(offset)
                fit = ols_line(xs, INDICATIONS)
                line = exact_weighted_line(xs, INDICATIONS, (Fraction(1),) * 12, None)
                value, va, cab, vf = exact_centred(line, 0.0)
                variance = exact_inverse_variance(
                    line[0], value, (va, cab, vf), NEW_INDICATION, U_NEW
                )
                result = inverse_prediction(
                    fit.slope, fit.intercept, fit.covariance, NEW_INDICATION, U_NEW
                )
                self.assertLess(abs(relative(result.u_first_order**2, variance)), 1e-9)


if __name__ == "__main__":
    unittest.main()
