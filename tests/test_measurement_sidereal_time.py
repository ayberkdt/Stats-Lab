"""Tests for the equation of the equinoxes, apparent and local sidereal time.

The roadmap fixture catalogue has no entry for these functions, so no ``FX-``
identifier is cited. The circular prints one worked evaluation, term 6 of the
nutation series (section 5.4.2); it prints no value of the equation of the
equinoxes, of GAST or of LAST. The oracles are therefore:

- the printed term 6 of the nutation series, written out in the test;
- the equation of the origins, eq. (6.2), printed with the same coefficients
  as eq. (2.14) and the polynomial of eq. (2.12) but with opposite signs:
  ``Eo = theta - GAST`` in arcseconds must equal it;
- an independent re-evaluation of eqs. (2.14), (5.12) and (5.19) written in
  this file with exact rational arithmetic for the arguments;
- identities (``GAST - GMST = E / 15``, ``LAST - GAST = 240 s per degree``),
  periodicity and symmetry;
- the small-angle polar-motion correction against the full rotation matrices
  built from the standard rotations ``R1``, ``R2``, ``R3`` of the circular's
  list of symbols.

References:
    [EQ-MEAS-TIME-030], [EQ-MEAS-TIME-031], [EQ-MEAS-TIME-032],
    [EQ-MEAS-TIME-033], [EQ-MEAS-TIME-034], [EQ-MEAS-TIME-035].

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from probstat.measurement import (
    EQUATION_OF_EQUINOXES_COMPLEMENTARY_TERMS,
    MEAN_OBLIQUITY_J2000_ARCSEC,
    NUTATION_LONGITUDE_TERMS_1_TO_30,
    LunisolarArguments,
    Ut1Epoch,
    earth_rotation_angle,
    equation_of_equinoxes_arcsec,
    equation_of_equinoxes_complementary_arcsec,
    equation_of_equinoxes_seconds,
    greenwich_apparent_sidereal_time,
    greenwich_mean_sidereal_time,
    local_sidereal_time,
    lunisolar_arguments,
    mean_obliquity_arcsec,
    nutation_in_longitude_arcsec,
    polar_motion_latitude_degrees,
    polar_motion_longitude_correction_arcsec,
    polar_motion_longitude_degrees,
    sidereal_times,
    tio_locator_arcsec,
    wobble_matrix,
)

ARCSEC = math.pi / 648000.0
TURN = Fraction(1296000)

# Eq. (5.19), re-typed here as exact rationals (arcseconds, T^0 .. T^4).
ARG_L = ("485868.249036", "1717915923.2178", "31.8792", "0.051635", "-0.00024470")
ARG_LP = ("1287104.79305", "129596581.0481", "-0.5532", "0.000136", "-0.00001149")
ARG_F = ("335779.526232", "1739527262.8478", "-12.7512", "-0.001037", "0.00000417")
ARG_D = ("1072260.70369", "1602961601.2090", "-6.3706", "0.006593", "-0.00003169")
ARG_OM = ("450160.398036", "-6962890.5431", "7.4722", "0.007702", "-0.00005939")
# Eq. (5.12).
OBLIQUITY = ("84381.406", "-46.836769", "-0.0001831", "0.00200340", "-0.000000576")
OBLIQUITY += ("-0.0000000434",)
# Eq. (2.12): the polynomial in parentheses (arcseconds, T^0 .. T^5).
GMST_POLY = (
    "0.014506",
    "4612.156534",
    "1.3915817",
    "-0.00000044",
    "-0.000029956",
    "-0.0000000368",
)


def exact_poly(coefficients: tuple[str, ...], t: Fraction) -> Fraction:
    """Return the exact value of a polynomial with decimal coefficients.

    Args:
        coefficients: Decimal strings of ``T^0, T^1, ...``.
        t: Exact argument.

    Returns:
        The value as a fraction.

    References:
        [EQ-MEAS-TIME-030]. The evaluation is a polynomial sum.

    """
    return sum((Fraction(c) * t**k for k, c in enumerate(coefficients)), Fraction(0))


def exact_angle(coefficients: tuple[str, ...], t: Fraction) -> float:
    """Return a fundamental argument in radians reduced exactly mod 360 degrees.

    Args:
        coefficients: Decimal strings of eq. (5.19).
        t: Exact ``T``.

    Returns:
        The angle in ``[0, 2 pi)``.

    References:
        [EQ-MEAS-TIME-030].

    """
    arcsec = exact_poly(coefficients, t) % TURN
    return float(arcsec) * ARCSEC


def reference_equation_of_equinoxes(t: Fraction, dpsi: float) -> float:
    """Evaluate eq. (2.14) with explicit sines, independently of the module.

    Args:
        t: Exact ``T``.
        dpsi: ``Delta psi`` in arcseconds.

    Returns:
        ``E`` in arcseconds.

    References:
        [EQ-MEAS-TIME-032], [REF-KAPLAN-USNO-C179-2005] (eq. 2.14).

    """
    om = exact_angle(ARG_OM, t)
    f = exact_angle(ARG_F, t)
    d = exact_angle(ARG_D, t)
    eps = float(exact_poly(OBLIQUITY, t)) * ARCSEC
    tf = float(t)
    return (
        dpsi * math.cos(eps)
        + 0.00264096 * math.sin(om)
        + 0.00006352 * math.sin(2 * om)
        + 0.00001175 * math.sin(2 * f - 2 * d + 3 * om)
        + 0.00001121 * math.sin(2 * f - 2 * d + om)
        - 0.00000455 * math.sin(2 * f - 2 * d + 2 * om)
        + 0.00000202 * math.sin(2 * f + 3 * om)
        + 0.00000198 * math.sin(2 * f + om)
        - 0.00000172 * math.sin(3 * om)
        - 0.00000087 * tf * math.sin(om)
    )


def reference_equation_of_origins(t: Fraction, dpsi: float) -> float:
    """Evaluate eq. (6.2), the equation of the origins, in arcseconds.

    Args:
        t: Exact ``T``.
        dpsi: ``Delta psi`` in arcseconds.

    Returns:
        ``Eo`` with the signs printed in eq. (6.2).

    References:
        [REF-KAPLAN-USNO-C179-2005] (eq. 6.2).

    """
    om = exact_angle(ARG_OM, t)
    f = exact_angle(ARG_F, t)
    d = exact_angle(ARG_D, t)
    eps = float(exact_poly(OBLIQUITY, t)) * ARCSEC
    tf = float(t)
    poly = (
        -0.014506
        - 4612.156534 * tf
        - 1.3915817 * tf**2
        + 0.00000044 * tf**3
        + 0.000029956 * tf**4
        + 0.0000000368 * tf**5
    )
    return (
        poly
        - dpsi * math.cos(eps)
        - 0.00264096 * math.sin(om)
        - 0.00006352 * math.sin(2 * om)
        - 0.00001175 * math.sin(2 * f - 2 * d + 3 * om)
        - 0.00001121 * math.sin(2 * f - 2 * d + om)
        + 0.00000455 * math.sin(2 * f - 2 * d + 2 * om)
        - 0.00000202 * math.sin(2 * f + 3 * om)
        - 0.00000198 * math.sin(2 * f + om)
        + 0.00000172 * math.sin(3 * om)
        + 0.00000087 * tf * math.sin(om)
    )


def r1(a: float) -> list[list[float]]:
    """Return ``R1(a)`` as printed in the circular's list of symbols.

    Args:
        a: Angle in radians.

    Returns:
        The 3 x 3 matrix.

    References:
        [EQ-MEAS-TIME-035].

    """
    c, s = math.cos(a), math.sin(a)
    return [[1.0, 0.0, 0.0], [0.0, c, s], [0.0, -s, c]]


def r2(a: float) -> list[list[float]]:
    """Return ``R2(a)`` as printed in the circular's list of symbols.

    Args:
        a: Angle in radians.

    Returns:
        The 3 x 3 matrix.

    References:
        [EQ-MEAS-TIME-035].

    """
    c, s = math.cos(a), math.sin(a)
    return [[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]]


def r3(a: float) -> list[list[float]]:
    """Return ``R3(a)`` as printed in the circular's list of symbols.

    Args:
        a: Angle in radians.

    Returns:
        The 3 x 3 matrix.

    References:
        [EQ-MEAS-TIME-035].

    """
    c, s = math.cos(a), math.sin(a)
    return [[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """Return the product of two 3 x 3 matrices.

    Args:
        a: Left matrix.
        b: Right matrix.

    Returns:
        ``a b``.

    References:
        [EQ-MEAS-TIME-035]. The product is plain matrix multiplication.

    """
    return [
        [math.fsum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)]
        for i in range(3)
    ]


def apply(w: list[list[float]], v: list[float]) -> list[float]:
    """Return ``w v``.

    Args:
        w: 3 x 3 matrix.
        v: Vector of length 3.

    Returns:
        The product.

    References:
        [EQ-MEAS-TIME-035]. The product is plain matrix multiplication.

    """
    return [math.fsum(w[i][k] * v[k] for k in range(3)) for i in range(3)]


def unit(lon_deg: float, lat_deg: float) -> list[float]:
    """Return the unit vector toward a geodetic longitude and latitude.

    Args:
        lon_deg: Longitude in degrees.
        lat_deg: Latitude in degrees.

    Returns:
        ``(cos phi cos lambda, cos phi sin lambda, sin phi)``.

    References:
        [EQ-MEAS-TIME-034] (eq. 6.10 with the height set to zero direction).

    """
    lon, lat = math.radians(lon_deg), math.radians(lat_deg)
    return [
        math.cos(lat) * math.cos(lon),
        math.cos(lat) * math.sin(lon),
        math.sin(lat),
    ]


class TestFundamentalArgumentsAndObliquity(unittest.TestCase):
    """Eqs. (5.12) and (5.19) against exact rational evaluation."""

    def test_arguments_against_exact_reduction(self) -> None:
        """Arguments equal the exactly reduced angles within 2e-12 rad.

        The float polynomial reaches 1.7e9 arcseconds per century, so the
        reduction is exact only to about 1e-12 rad at |T| = 1, hence the
        absolute tolerance rather than a relative one.

        References:
            [EQ-MEAS-TIME-030].

        """
        for t in (Fraction(0), Fraction(1, 4), Fraction(-3, 10), Fraction(1, 1)):
            a = lunisolar_arguments(float(t))
            for got, coefficients in (
                (a.l, ARG_L),
                (a.l_prime, ARG_LP),
                (a.f, ARG_F),
                (a.d, ARG_D),
                (a.omega, ARG_OM),
            ):
                self.assertAlmostEqual(got, exact_angle(coefficients, t), delta=2e-12)

    def test_omega_at_j2000(self) -> None:
        """At T = 0, Omega is 450160.398036 arcseconds, 125.044555 degrees.

        References:
            [EQ-MEAS-TIME-030].

        """
        omega = lunisolar_arguments(0.0).omega
        self.assertAlmostEqual(omega, 450160.398036 * ARCSEC, delta=1e-15)
        self.assertAlmostEqual(math.degrees(omega), 125.044555, places=6)

    def test_mean_obliquity_exact(self) -> None:
        """Eq. (5.12) matches the exact polynomial at rel 1e-12.

        References:
            [EQ-MEAS-TIME-030].

        """
        self.assertEqual(mean_obliquity_arcsec(0.0), MEAN_OBLIQUITY_J2000_ARCSEC)
        for t in (Fraction(1, 4), Fraction(-7, 10), Fraction(2)):
            want = float(exact_poly(OBLIQUITY, t))
            self.assertAlmostEqual(
                mean_obliquity_arcsec(float(t)) / want, 1.0, delta=1e-12
            )

    def test_arguments_are_in_range(self) -> None:
        """All five arguments lie in [0, 2 pi) for far-away epochs.

        References:
            [EQ-MEAS-TIME-030].

        """
        for t in (-5.0, -0.123, 3.7, 20.0):
            a = lunisolar_arguments(t)
            for value in (a.l, a.l_prime, a.f, a.d, a.omega):
                self.assertTrue(0.0 <= value < 2.0 * math.pi)


class TestNutationLongitude(unittest.TestCase):
    """Eqs. (5.15) and (5.16) with the printed terms."""

    def test_table_shape(self) -> None:
        """The table has 30 lunisolar rows with five integer multipliers.

        References:
            [EQ-MEAS-TIME-031].

        """
        self.assertEqual(len(NUTATION_LONGITUDE_TERMS_1_TO_30), 30)
        for multipliers, _s, _sd, _cp in NUTATION_LONGITUDE_TERMS_1_TO_30:
            self.assertEqual(len(multipliers), 5)
        first = NUTATION_LONGITUDE_TERMS_1_TO_30[0]
        self.assertEqual(first, ((0, 0, 0, 0, 1), -17.2064161, -0.0174666, 0.0033386))

    def test_circular_worked_term_6(self) -> None:
        """Printed term 6: ``Phi = l' + 2F - 2D + 2 Omega`` and its Delta psi.

        The circular prints ``Delta psi_6 = (-0.0516821 + 0.0001226 T) sin Phi_6
        - 0.0000524 cos Phi_6`` (section 5.4.2). The table row 6 is used
        through the module and the printed expression is evaluated here from
        the exactly reduced arguments.

        References:
            [EQ-MEAS-TIME-031], [REF-KAPLAN-USNO-C179-2005] (section 5.4.2).

        """
        row6 = NUTATION_LONGITUDE_TERMS_1_TO_30[5]
        self.assertEqual(row6[0], (0, 1, 2, -2, 2))
        for t in (Fraction(0), Fraction(1, 4), Fraction(-3, 10)):
            phi = (
                exact_angle(ARG_LP, t)
                + 2 * exact_angle(ARG_F, t)
                - 2 * exact_angle(ARG_D, t)
                + 2 * exact_angle(ARG_OM, t)
            )
            tf = float(t)
            want = (-0.0516821 + 0.0001226 * tf) * math.sin(phi) - 0.0000524 * math.cos(
                phi
            )
            got = nutation_in_longitude_arcsec(tf, terms=(row6,))
            self.assertAlmostEqual(got, want, delta=1e-11)

    def test_series_against_independent_sum(self) -> None:
        """The 30-term sum equals a naive sum over exactly reduced arguments.

        References:
            [EQ-MEAS-TIME-031].

        """
        for t in (Fraction(0), Fraction(1, 4), Fraction(-3, 10), Fraction(9, 10)):
            args = (
                exact_angle(ARG_L, t),
                exact_angle(ARG_LP, t),
                exact_angle(ARG_F, t),
                exact_angle(ARG_D, t),
                exact_angle(ARG_OM, t),
            )
            tf = float(t)
            want = 0.0
            for (ml, mlp, mf, md, mo), s, sd, cp in NUTATION_LONGITUDE_TERMS_1_TO_30:
                phi = ml * args[0] + mlp * args[1] + mf * args[2] + md * args[3]
                phi += mo * args[4]
                want += (s + sd * tf) * math.sin(phi) + cp * math.cos(phi)
            got = nutation_in_longitude_arcsec(tf)
            self.assertAlmostEqual(got, want, delta=1e-10)

    def test_leading_term_dominates_at_j2000(self) -> None:
        """At T = 0 the partial sum is within the sum of printed amplitudes.

        References:
            [EQ-MEAS-TIME-031].

        """
        bound = sum(
            math.hypot(s, cp) for _m, s, _sd, cp in NUTATION_LONGITUDE_TERMS_1_TO_30
        )
        got = nutation_in_longitude_arcsec(0.0)
        self.assertLess(abs(got), bound)
        self.assertLess(abs(got), 17.3)

    def test_empty_terms_give_zero(self) -> None:
        """No terms give a zero sum.

        References:
            [EQ-MEAS-TIME-031].

        """
        self.assertEqual(nutation_in_longitude_arcsec(0.3, terms=()), 0.0)


class TestEquationOfEquinoxes(unittest.TestCase):
    """Eq. (2.14) and its consistency with eq. (6.2)."""

    def test_against_independent_formula(self) -> None:
        """E equals the explicit-sine evaluation at rel 1e-12.

        References:
            [EQ-MEAS-TIME-032].

        """
        for t in (Fraction(0), Fraction(1, 4), Fraction(-3, 10), Fraction(9, 10)):
            dpsi = nutation_in_longitude_arcsec(float(t))
            want = reference_equation_of_equinoxes(t, dpsi)
            got = equation_of_equinoxes_arcsec(float(t))
            self.assertAlmostEqual(got / want, 1.0, delta=1e-12)
            self.assertAlmostEqual(got, want, delta=1e-11)

    def test_explicit_dpsi_is_used(self) -> None:
        """A caller-supplied Delta psi replaces the series.

        References:
            [EQ-MEAS-TIME-032].

        """
        t = Fraction(1, 4)
        want = reference_equation_of_equinoxes(t, -9.25)
        got = equation_of_equinoxes_arcsec(float(t), dpsi_arcsec=-9.25)
        self.assertAlmostEqual(got, want, delta=1e-11)

    def test_traditional_form_without_complementary_terms(self) -> None:
        """Without the complementary terms E is exactly Delta psi cos(eps).

        References:
            [EQ-MEAS-TIME-032], [REF-KAPLAN-USNO-C179-2005] (section 5.4.2).

        """
        t = 0.37
        eps = mean_obliquity_arcsec(t) * ARCSEC
        got = equation_of_equinoxes_arcsec(t, dpsi_arcsec=11.5, complementary=False)
        self.assertAlmostEqual(got / (11.5 * math.cos(eps)), 1.0, delta=1e-14)

    def test_complementary_terms_are_printed_nine(self) -> None:
        """The nine printed complementary terms are present with their signs.

        References:
            [EQ-MEAS-TIME-032].

        """
        terms = EQUATION_OF_EQUINOXES_COMPLEMENTARY_TERMS
        self.assertEqual(len(terms), 9)
        amplitudes = [a for a, _m, _k in terms]
        self.assertEqual(
            amplitudes,
            [
                0.00264096,
                0.00006352,
                0.00001175,
                0.00001121,
                -0.00000455,
                0.00000202,
                0.00000198,
                -0.00000172,
                -0.00000087,
            ],
        )

    def test_equation_of_origins_identity(self) -> None:
        """``theta - GAST`` in arcseconds equals the printed eq. (6.2).

        With ``wrap=False`` GAST is ``86400 theta + (poly + E) / 15`` and so
        ``-15 (GAST - 86400 theta) = -(poly + E) = Eo``. The two printed
        equations carry the same coefficients with opposite signs, so this
        checks the transcription of eq. (2.14) against eq. (6.2) and of the
        polynomial of eq. (2.12) as stored in ``earth_time``. The comparison
        subtracts numbers near 1e5 s, so the tolerance is 1e-8 arcsecond.

        References:
            [EQ-MEAS-TIME-032], [EQ-MEAS-TIME-024],
            [REF-KAPLAN-USNO-C179-2005] (eqs. 2.12, 2.14, 6.2).

        """
        for whole, frac in ((0, 0.0), (3652, 0.25), (-9131, 0.8), (9500, 0.123456)):
            ut1 = Ut1Epoch(whole, frac)
            t = Fraction(whole) / 36525 + Fraction(frac) / 36525
            tf = float(t)
            dpsi = nutation_in_longitude_arcsec(tf)
            gast = greenwich_apparent_sidereal_time(ut1, tf, wrap=False)
            theta = earth_rotation_angle(ut1)
            eo = -15.0 * (gast - 86400.0 * theta)
            self.assertAlmostEqual(
                eo, reference_equation_of_origins(t, dpsi), delta=1e-8
            )

    def test_gast_minus_gmst_is_e_over_15(self) -> None:
        """``GAST - GMST = E / 15`` seconds (eq. 2.13).

        References:
            [EQ-MEAS-TIME-033].

        """
        for whole, frac in ((0, 0.0), (3652, 0.25), (-9131, 0.8)):
            ut1 = Ut1Epoch(whole, frac)
            tf = (whole + frac) / 36525.0
            gast = greenwich_apparent_sidereal_time(ut1, tf, wrap=False)
            gmst = greenwich_mean_sidereal_time(ut1, tf, wrap=False)
            e15 = equation_of_equinoxes_seconds(tf)
            self.assertAlmostEqual(gast - gmst, e15, delta=1e-10)
            self.assertAlmostEqual(e15 * 15.0, equation_of_equinoxes_arcsec(tf))

    def test_complementary_terms_periodic_in_each_argument(self) -> None:
        """Adding 2 pi to any argument leaves the complementary sum unchanged.

        References:
            [EQ-MEAS-TIME-032].

        """
        base = lunisolar_arguments(0.21)
        want = equation_of_equinoxes_complementary_arcsec(base, 0.21)
        tau = 2.0 * math.pi
        for k in range(5):
            values = [base.l, base.l_prime, base.f, base.d, base.omega]
            values[k] += 3 * tau
            shifted = LunisolarArguments(*values)
            got = equation_of_equinoxes_complementary_arcsec(shifted, 0.21)
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_complementary_terms_are_odd(self) -> None:
        """Negating the arguments negates the complementary sum (all sines).

        References:
            [EQ-MEAS-TIME-032].

        """
        a = lunisolar_arguments(-0.4)
        b = LunisolarArguments(-a.l, -a.l_prime, -a.f, -a.d, -a.omega)
        for t in (-0.4, 0.0, 0.9):
            plus = equation_of_equinoxes_complementary_arcsec(a, t)
            minus = equation_of_equinoxes_complementary_arcsec(b, t)
            self.assertAlmostEqual(plus + minus, 0.0, delta=1e-15)

    def test_refuses_non_finite(self) -> None:
        """A non-finite epoch is refused.

        References:
            [EQ-MEAS-TIME-032].

        """
        with self.assertRaises(ValueError):
            equation_of_equinoxes_arcsec(float("nan"))
        with self.assertRaises(ValueError):
            equation_of_equinoxes_arcsec(0.1, dpsi_arcsec=float("inf"))


class TestSiderealTime(unittest.TestCase):
    """Eqs. (2.13) and (2.15)."""

    def test_last_minus_gast_is_240_seconds_per_degree(self) -> None:
        """``LAST - GAST = 240 lambda`` s, and the same for LMST and GMST.

        References:
            [EQ-MEAS-TIME-033].

        """
        ut1 = Ut1Epoch(8000, 0.6)
        tf = 8000.6 / 36525.0
        for lon in (-122.4194, -0.5, 0.0, 2.3522, 139.6917, 179.9):
            st = sidereal_times(ut1, tf, lon, 20.0)
            self.assertEqual(st.longitude_degrees, lon)
            self.assertAlmostEqual(
                (st.last - st.gast) % 86400.0, (240.0 * lon) % 86400.0
            )
            self.assertAlmostEqual(
                (st.lmst - st.gmst) % 86400.0, (240.0 * lon) % 86400.0
            )

    def test_local_time_wraps_and_is_periodic_in_longitude(self) -> None:
        """A full turn of longitude (360 degrees = 86400 s) changes nothing.

        References:
            [EQ-MEAS-TIME-033].

        """
        base = local_sidereal_time(50000.0, 30.0)
        again = local_sidereal_time(50000.0, 390.0)
        self.assertAlmostEqual(base, again, delta=1e-9)
        self.assertTrue(0.0 <= local_sidereal_time(86399.0, 170.0) < 86400.0)

    def test_one_ut1_day_adds_the_sidereal_gain(self) -> None:
        """At fixed T, one UT1 day advances GAST by ``86400 * 0.00273781191135448``.

        The increment 236.546949 s per UT1 day is derived in the registry
        entry of eq. (2.12); here it is recomputed from the printed rate.

        References:
            [EQ-MEAS-TIME-033], [EQ-MEAS-TIME-024].

        """
        tf = 0.25
        a = greenwich_apparent_sidereal_time(Ut1Epoch(100, 0.3), tf, wrap=False)
        b = greenwich_apparent_sidereal_time(Ut1Epoch(101, 0.3), tf, wrap=False)
        gain = 86400.0 * 0.00273781191135448
        self.assertAlmostEqual(b - a, gain, delta=1e-8)

    def test_wrapped_times_are_in_range(self) -> None:
        """GAST, LMST and LAST are in [0, 86400).

        References:
            [EQ-MEAS-TIME-033].

        """
        for whole in (-20000, -1, 0, 1, 9000):
            st = sidereal_times(Ut1Epoch(whole, 0.9), whole / 36525.0, 100.0, -33.0)
            for value in (st.gmst, st.gast, st.lmst, st.last):
                self.assertTrue(0.0 <= value < 86400.0)

    def test_last_uses_the_polar_motion_longitude(self) -> None:
        """With xp, yp the longitude of eq. (2.16) enters LMST and LAST.

        References:
            [EQ-MEAS-TIME-033], [EQ-MEAS-TIME-034].

        """
        ut1 = Ut1Epoch(8000, 0.6)
        tf = 8000.6 / 36525.0
        xp, yp, lon, lat = 0.12, 0.43, -75.0, 48.0
        st = sidereal_times(ut1, tf, lon, lat, xp_arcsec=xp, yp_arcsec=yp)
        corrected = (
            lon
            + (xp * math.sin(math.radians(lon)) + yp * math.cos(math.radians(lon)))
            * math.tan(math.radians(lat))
            / 3600.0
        )
        self.assertAlmostEqual(st.longitude_degrees / corrected, 1.0, delta=1e-12)
        plain = sidereal_times(ut1, tf, lon, lat)
        shift = (st.last - plain.last + 43200.0) % 86400.0 - 43200.0
        self.assertAlmostEqual(shift, 240.0 * (corrected - lon), delta=1e-8)

    def test_explicit_dpsi_flows_through(self) -> None:
        """A supplied Delta psi changes GAST by ``cos(eps) d(Delta psi) / 15``.

        References:
            [EQ-MEAS-TIME-033].

        """
        ut1 = Ut1Epoch(5000, 0.25)
        tf = 5000.25 / 36525.0
        a = greenwich_apparent_sidereal_time(ut1, tf, dpsi_arcsec=1.0, wrap=False)
        b = greenwich_apparent_sidereal_time(ut1, tf, dpsi_arcsec=2.0, wrap=False)
        eps = mean_obliquity_arcsec(tf) * ARCSEC
        self.assertAlmostEqual(b - a, math.cos(eps) / 15.0, delta=1e-10)


class TestPolarMotion(unittest.TestCase):
    """Eqs. (2.16), (6.20), (6.21) against the full rotation matrices."""

    def test_wobble_closed_form_equals_product_of_rotations(self) -> None:
        """Eq. (6.15), left form, equals ``R3(-s') R2(xp) R1(yp)`` of eq. (6.13).

        References:
            [EQ-MEAS-TIME-035].

        """
        for xp, yp, sp in ((0.3, -0.2, 0.0), (-0.25, 0.41, -0.0003), (60.0, 45.0, 2.0)):
            w = wobble_matrix(xp, yp, sp)
            product = matmul(matmul(r3(-sp * ARCSEC), r2(xp * ARCSEC)), r1(yp * ARCSEC))
            for i in range(3):
                for j in range(3):
                    self.assertAlmostEqual(w[i][j], product[i][j], delta=1e-15)

    def test_first_order_matrix_error_is_second_order(self) -> None:
        """The first-order matrix differs from the full one by O(angle^2).

        References:
            [EQ-MEAS-TIME-035].

        """
        sp = tio_locator_arcsec(0.26)
        for scale in (1.0, 0.5):
            xp, yp = 0.3 * scale, -0.2 * scale
            full = wobble_matrix(xp, yp, sp)
            first = wobble_matrix(xp, yp, sp, first_order=True)
            worst = max(
                abs(full[i][j] - first[i][j]) for i in range(3) for j in range(3)
            )
            self.assertLess(worst, 5e-12 * scale**2)
        self.assertEqual(
            wobble_matrix(0.3, -0.2, 0.0, first_order=True)[0][2], -0.3 * ARCSEC
        )

    def test_wobble_is_orthogonal(self) -> None:
        """The closed form is orthogonal with unit determinant.

        References:
            [EQ-MEAS-TIME-035].

        """
        w = [list(row) for row in wobble_matrix(0.31, 0.42, -0.001)]
        wt = [[w[j][i] for j in range(3)] for i in range(3)]
        prod = matmul(w, wt)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(prod[i][j], 1.0 if i == j else 0.0, delta=1e-15)

    def test_tio_locator(self) -> None:
        """``s' = -47 microarcseconds T``: -47e-6 arcsecond per century.

        References:
            [EQ-MEAS-TIME-035].

        """
        self.assertAlmostEqual(tio_locator_arcsec(1.0), -47e-6, delta=1e-20)
        self.assertEqual(tio_locator_arcsec(0.0), 0.0)
        self.assertAlmostEqual(tio_locator_arcsec(-2.5), 117.5e-6, delta=1e-18)

    def test_longitude_correction_against_full_matrix(self) -> None:
        """Eq. (2.16) agrees with the longitude of ``W r`` to second order.

        The longitude of the rotated unit vector is ``atan2(y, x)``. Halving
        ``xp`` and ``yp`` must quarter the discrepancy (ratio 4 within 5 %),
        and the correction itself must be recovered to 1e-5 of its size.

        References:
            [EQ-MEAS-TIME-034], [REF-KAPLAN-USNO-C179-2005] (eq. 6.20).

        """
        for lon, lat in ((-122.4, 37.8), (10.0, 52.5), (139.7, -35.7), (-70.0, 5.0)):
            gaps = []
            for scale in (1.0, 0.5):
                xp, yp = 0.30 * scale, -0.20 * scale
                w = [list(r) for r in wobble_matrix(xp, yp)]
                v = apply(w, unit(lon, lat))
                lon_full = math.degrees(math.atan2(v[1], v[0]))
                lon_formula = polar_motion_longitude_degrees(lon, lat, xp, yp)
                gaps.append(abs(lon_formula - lon_full))
                shift = polar_motion_longitude_correction_arcsec(lon, lat, xp, yp)
                self.assertAlmostEqual(
                    (lon_full - lon) * 3600.0, shift, delta=1e-5 * max(abs(shift), 1e-3)
                )
            self.assertGreater(gaps[0], 0.0)
            self.assertAlmostEqual(gaps[0] / gaps[1], 4.0, delta=0.2)

    def test_latitude_correction_against_full_matrix(self) -> None:
        """Eq. (6.21) agrees with the latitude of ``W r`` to second order.

        References:
            [EQ-MEAS-TIME-034], [REF-KAPLAN-USNO-C179-2005] (eq. 6.21).

        """
        for lon, lat in ((-122.4, 37.8), (10.0, 52.5), (139.7, -35.7)):
            gaps = []
            for scale in (1.0, 0.5):
                xp, yp = 0.30 * scale, -0.20 * scale
                w = [list(r) for r in wobble_matrix(xp, yp)]
                v = apply(w, unit(lon, lat))
                lat_full = math.degrees(math.asin(v[2]))
                lat_formula = polar_motion_latitude_degrees(lon, lat, xp, yp)
                gaps.append(abs(lat_formula - lat_full))
                self.assertAlmostEqual(
                    (lat_full - lat) * 3600.0,
                    (lat_formula - lat) * 3600.0,
                    delta=1e-5,
                )
            self.assertAlmostEqual(gaps[0] / gaps[1], 4.0, delta=0.4)

    def test_symmetries(self) -> None:
        """The correction is odd in (xp, yp), in latitude and under lon + 180.

        References:
            [EQ-MEAS-TIME-034].

        """
        c = polar_motion_longitude_correction_arcsec(40.0, 35.0, 0.2, 0.3)
        self.assertAlmostEqual(
            polar_motion_longitude_correction_arcsec(40.0, 35.0, -0.2, -0.3),
            -c,
            delta=1e-15,
        )
        self.assertAlmostEqual(
            polar_motion_longitude_correction_arcsec(40.0, -35.0, 0.2, 0.3),
            -c,
            delta=1e-15,
        )
        self.assertAlmostEqual(
            polar_motion_longitude_correction_arcsec(220.0, 35.0, 0.2, 0.3),
            -c,
            delta=1e-14,
        )
        self.assertEqual(
            polar_motion_longitude_correction_arcsec(40.0, 0.0, 0.2, 0.3), 0.0
        )

    def test_zero_pole_offset_changes_nothing(self) -> None:
        """With xp = yp = 0 the longitude and latitude are returned as given.

        References:
            [EQ-MEAS-TIME-034].

        """
        self.assertEqual(polar_motion_longitude_degrees(12.5, 40.0, 0.0, 0.0), 12.5)
        self.assertEqual(polar_motion_latitude_degrees(12.5, 40.0, 0.0, 0.0), 40.0)

    def test_closed_form_value(self) -> None:
        """A hand evaluation of eq. (2.16) at one place.

        ``(0.2 sin 30 deg + 0.4 cos 30 deg) tan 45 deg = 0.1 + 0.34641016 =
        0.44641016`` arcsecond, so lambda = 30 + 0.44641016 / 3600 degrees.

        References:
            [EQ-MEAS-TIME-034].

        """
        want = 0.1 + 0.4 * math.sqrt(3.0) / 2.0
        got = polar_motion_longitude_correction_arcsec(30.0, 45.0, 0.2, 0.4)
        self.assertAlmostEqual(got / want, 1.0, delta=1e-12)
        self.assertAlmostEqual(
            polar_motion_longitude_degrees(30.0, 45.0, 0.2, 0.4)
            / (30.0 + want / 3600.0),
            1.0,
            delta=1e-14,
        )

    def test_refuses_polar_latitude_and_non_finite(self) -> None:
        """The formula is refused at the poles and for non-finite input.

        References:
            [EQ-MEAS-TIME-034].

        """
        for lat in (90.0, -90.0, 95.0):
            with self.assertRaises(ValueError):
                polar_motion_longitude_degrees(10.0, lat, 0.1, 0.1)
            with self.assertRaises(ValueError):
                polar_motion_latitude_degrees(10.0, lat, 0.1, 0.1)
        with self.assertRaises(ValueError):
            polar_motion_longitude_degrees(float("nan"), 10.0, 0.1, 0.1)
        with self.assertRaises(ValueError):
            polar_motion_longitude_degrees(10.0, 10.0, float("inf"), 0.1)
        with self.assertRaises(ValueError):
            wobble_matrix(float("nan"), 0.0)
        with self.assertRaises(ValueError):
            local_sidereal_time(float("nan"), 10.0)


if __name__ == "__main__":
    unittest.main()
