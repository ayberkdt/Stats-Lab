"""Tests for TDB, UT1, the Earth rotation angle and sidereal time.

The roadmap fixture catalogue has no entry for these functions, so no ``FX-``
identifier is cited. The oracles are:

- the numbers printed in USNO Circular 179 (Kaplan, 2005): the event
  ``JD 2443144.5003725``, ``AT = 32 s`` from 1999 through 2005, the rotation
  period ``86164.0989036903511 s``, the nominal angular velocity
  ``7.292115e-5 rad/s``, the factor ``1.002738`` and the bound of 2 ms on
  ``TDB - TT``;
- the rows of IERS Bulletin A of 26 November 2026 copied below (MJD 61364 to
  61370, the combined values with their errors, and six predicted rows);
- exact rational arithmetic (``fractions.Fraction``) for the linear and
  polynomial formulas, an independent route to the double evaluation;
- a seeded Monte Carlo run compared within a few standard errors for the
  propagation of the uncertainty of ``UT1 - UTC``.

The circular prints no worked numerical example for the Earth rotation angle
or for sidereal time; the checks of those formulas are the identities above
and the evaluation at J2000.0, not a printed result.

References:
    [EQ-MEAS-TIME-020], [EQ-MEAS-TIME-021], [EQ-MEAS-TIME-022],
    [EQ-MEAS-TIME-023], [EQ-MEAS-TIME-024], [EQ-MEAS-TIME-025],
    [EQ-MEAS-TIME-026].

"""

from __future__ import annotations

import math
import random
import unittest
from datetime import date
from decimal import Decimal, getcontext
from fractions import Fraction

from uncertis.foundations.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    BULLETIN_A_PREDICTION,
    EARTH_ROTATION_RATE,
    IANA_LEAP_SECOND_TABLE,
    NTP_EPOCH,
    TDB_MINUS_TT_TERMS,
    BulletinAPrediction,
    LeapSecondTable,
    Ut1Epoch,
    Ut1UtcTable,
    UtcCalendar,
    besselian_year,
    bulletin_a_ut1_minus_utc,
    convert_scale,
    date_to_ntp,
    delta_t_seconds,
    earth_angular_velocity,
    earth_rotation_angle,
    earth_rotation_angle_uncertainty,
    earth_rotation_period_seconds,
    greenwich_mean_sidereal_time,
    julian_centuries_tt,
    mjd_of_utc,
    tai_minus_utc,
    tdb_minus_tt,
    tdb_minus_tt_at,
    ut1_epoch,
    ut2_minus_ut1,
    utc_to_earth_time,
)

# IERS Bulletin A, Vol. XXXIX No. 048, 26 November 2026, "COMBINED EARTH
# ORIENTATION PARAMETERS" (lines 73 to 79 of the text file): MJD, UT1-UTC in
# seconds as printed, and its printed error.
BULLETIN_ROWS: tuple[tuple[int, str, str], ...] = (
    (61364, "-0.076561", "0.000010"),
    (61365, "-0.078384", "0.000009"),
    (61366, "-0.080119", "0.000010"),
    (61367, "-0.081676", "0.000013"),
    (61368, "-0.082975", "0.000012"),
    (61369, "-0.084020", "0.000011"),
    (61370, "-0.084960", "0.000017"),
)

# The same bulletin, "PREDICTIONS" table (lines 101 and 107 and others):
# MJD and the printed predicted UT1-UTC in seconds.
BULLETIN_PREDICTED: tuple[tuple[int, str], ...] = (
    (61371, "-0.08587"),
    (61377, "-0.09389"),
    (61400, "-0.11524"),
    (61500, "-0.22655"),
    (61600, "-0.28657"),
    (61700, "-0.25496"),
)


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


def bulletin_table(with_errors: bool = True) -> Ut1UtcTable:
    """Return the table of the seven combined rows of the bulletin.

    Args:
        with_errors: Attach the printed errors.

    Returns:
        The table.

    References:
        [EQ-MEAS-TIME-021], [REF-IERS-BULLETIN-A-2026-11-26]. No mathematical
        equation is evaluated.

    """
    return Ut1UtcTable(
        tuple(r[0] for r in BULLETIN_ROWS),
        tuple(float(r[1]) for r in BULLETIN_ROWS),
        tuple(float(r[2]) for r in BULLETIN_ROWS) if with_errors else None,
        label="IERS Bulletin A 2026-11-26",
    )


def mjd_calendar(mjd: int, seconds: float = 0.0) -> UtcCalendar:
    """Return the UTC reading at an MJD day and seconds of day.

    Args:
        mjd: Integer modified Julian day.
        seconds: Seconds since midnight, below 86400.

    Returns:
        The calendar reading, built from the proleptic ordinal of the day
        (MJD 0 is 1858-11-17, ordinal 678576).

    References:
        [EQ-MEAS-TIME-021]. No mathematical equation is evaluated.

    """
    day = date.fromordinal(678576 + mjd)
    whole = int(seconds)
    return UtcCalendar(
        day,
        whole // 3600,
        whole % 3600 // 60,
        whole % 60,
        seconds - whole,
    )


def exact_era(ut1: Ut1Epoch) -> Fraction:
    """Return the Earth rotation angle by exact rational arithmetic.

    Args:
        ut1: UT1 instant.

    Returns:
        ``frac(0.7790572732640 + 1.00273781191135448 DU)`` as a fraction.

    References:
        [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005] (eq. 2.10).

    """
    du = Fraction(ut1.whole) + Fraction(ut1.fraction)
    theta = Fraction("0.7790572732640") + Fraction("1.00273781191135448") * du
    return theta - (theta.numerator // theta.denominator)


def circular_gap(a: float, b: float) -> float:
    """Return the distance of two angles in rotations on the circle.

    Args:
        a: First angle in rotations.
        b: Second angle in rotations.

    Returns:
        The smaller arc, in ``[0, 0.5]``.

    References:
        [EQ-MEAS-TIME-023]. No mathematical equation is evaluated.

    """
    d = (a - b) % 1.0
    return min(d, 1.0 - d)


class PrintedCircularNumbers(unittest.TestCase):
    """Every number the circular prints for these formulas [EQ-MEAS-TIME-020]."""

    def test_usno179_event_t0_jd_2443144_5003725(self) -> None:
        """1977-01-01 00:00:00 TAI is 00:00:32.184 TT, JD 2443144.5003725.

        The circular prints the event (printed page 13, PDF page 27) and the
        relation ``TT = TAI + 32.184 s`` (eq. 2.4).

        References:
            [EQ-MEAS-TIME-002], [REF-KAPLAN-USNO-C179-2005].

        """
        tai = TimeStamp(float(date_to_ntp(date(1977, 1, 1))), TimeScale.TAI, NTP_EPOCH)
        tt = convert_scale(tai, TimeScale.TT)
        self.assertAlmostEqual(tt.seconds - tai.seconds, 32.184, delta=1e-6)
        jd_tt = 2415020.5 + tt.seconds / 86400.0
        self.assertLessEqual(abs(jd_tt - 2443144.5003725), half_unit("0.0000001"))
        # the day count itself: date.toordinal gives JD 2443144.5 for the date
        self.assertEqual(date(1977, 1, 1).toordinal() + 1721424.5, 2443144.5)

    def test_usno179_at_is_32_s_from_1999_through_2005(self) -> None:
        """``AT = TAI - UTC = 32 s`` on every month start of 1999 to 2005.

        The circular prints "from 1999 through 2005, AT = 32 s" (printed
        page 9, PDF page 23); the shipped list is the oracle of the rows.

        References:
            [EQ-MEAS-TIME-010], [REF-KAPLAN-USNO-C179-2005].

        """
        for year in range(1999, 2006):
            for month in range(1, 13):
                self.assertEqual(tai_minus_utc(date(year, month, 1)), 32.0)
        self.assertEqual(tai_minus_utc(date(2005, 12, 31)), 32.0)
        self.assertEqual(tai_minus_utc(date(1998, 12, 31)), 31.0)
        self.assertEqual(tai_minus_utc(date(2006, 1, 1)), 33.0)

    def test_usno179_rotation_period_86164_0989036903511(self) -> None:
        """The period ``86400 / 1.00273781191135448`` matches the print.

        A double keeps about eleven decimals, so the printed 13 decimals are
        compared with exact decimal arithmetic at half a unit; the float
        function agrees to its own resolution.

        References:
            [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

        """
        getcontext().prec = 40
        exact = Decimal(86400) / Decimal("1.00273781191135448")
        printed = "86164.0989036903511"
        self.assertLessEqual(
            abs(exact - Decimal(printed)),
            Decimal(half_unit(printed)) * Decimal("1.0000001"),
        )
        self.assertLess(abs(earth_rotation_period_seconds() - float(printed)), 1e-10)

    def test_usno179_nominal_angular_velocity_7_292115e_5(self) -> None:
        """``2 pi 1.00273781191135448 / 86400`` is the printed 7.292115e-5.

        The agreement is to half a unit of the last printed digit (computed
        7.29211514670698e-5, difference 1.47e-12 against 5e-12).

        References:
            [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

        """
        omega = earth_angular_velocity()
        self.assertLessEqual(abs(omega - 7.292115e-5), 0.5e-11)
        self.assertAlmostEqual(omega, 2.0 * math.pi / earth_rotation_period_seconds())

    def test_usno179_sidereal_solar_ratio_1_002738(self) -> None:
        """The printed ratio 1.002738 is the rate to half a unit.

        References:
            [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

        """
        self.assertLessEqual(abs(EARTH_ROTATION_RATE - 1.002738), half_unit("1.002738"))

    def test_usno179_tdb_minus_tt_below_2_ms_and_annual_term(self) -> None:
        """``|TDB - TT| < 2 ms`` from 1600 to 2200; the main term is annual.

        The printed bound is checked on a dense scan of ``T`` from -4 to 2
        centuries; the sum of the amplitudes is also below it. The 10
        microsecond accuracy of the truncation is not checked (the long
        series was not read).

        References:
            [EQ-MEAS-TIME-020], [REF-KAPLAN-USNO-C179-2005].

        """
        peak = max(abs(tdb_minus_tt(k / 2000.0)) for k in range(-8000, 4001))
        self.assertLess(peak, 0.002)
        self.assertGreater(peak, 0.001657)
        self.assertLess(sum(a for a, _, _, _ in TDB_MINUS_TT_TERMS), 0.002)
        # the dominant frequency 628.3076 rad/century is one year (2 pi * 100)
        self.assertLess(abs(628.3076 / (2.0 * math.pi * 100.0) - 1.0), 2e-5)


class TdbSeries(unittest.TestCase):
    """Eq. (2.6) of the circular [EQ-MEAS-TIME-020]."""

    def test_series_equals_independent_summation(self) -> None:
        """The seven terms typed from the page image give the same sum.

        References:
            [EQ-MEAS-TIME-020], [REF-KAPLAN-USNO-C179-2005].

        """
        for t in (-1.0, -0.123, 0.0, 0.2698, 0.5, 2.0):
            terms = [
                0.001657 * math.sin(628.3076 * t + 6.2401),
                0.000022 * math.sin(575.3385 * t + 4.2970),
                0.000014 * math.sin(1256.6152 * t + 6.1969),
                0.000005 * math.sin(606.9777 * t + 4.0212),
                0.000005 * math.sin(52.9691 * t + 0.4444),
                0.000002 * math.sin(21.3299 * t + 5.5431),
                0.000010 * t * math.sin(628.3076 * t + 4.2490),
            ]
            self.assertLess(abs(tdb_minus_tt(t) - math.fsum(terms)), 1e-15)

    def test_value_at_j2000(self) -> None:
        """At ``T = 0`` the sum of the sines of the phases is -0.0000957574 s.

        References:
            [EQ-MEAS-TIME-020].

        """
        phases = (6.2401, 4.2970, 6.1969, 4.0212, 0.4444, 5.5431)
        amps = (0.001657, 0.000022, 0.000014, 0.000005, 0.000005, 0.000002)
        expected = math.fsum(a * math.sin(p) for a, p in zip(amps, phases, strict=True))
        self.assertLess(abs(tdb_minus_tt(0.0) - expected), 1e-15)
        self.assertLess(abs(tdb_minus_tt(0.0) - (-9.575743486e-05)), 1e-13)

    def test_centuries_of_a_tt_stamp_by_julian_day_count(self) -> None:
        """``T`` from a TT stamp equals ``(JD - 2451545.0) / 36525`` by ordinals.

        References:
            [EQ-MEAS-TIME-020].

        """
        day = date(2026, 11, 25)
        seconds = 43200.0 + 37.0 + 32.184
        tt = TimeStamp(date_to_ntp(day) + seconds, TimeScale.TT, NTP_EPOCH)
        jd = day.toordinal() + 1721424.5 + seconds / 86400.0
        self.assertLess(
            abs(julian_centuries_tt(tt) - (jd - 2451545.0) / 36525.0), 1e-13
        )
        self.assertEqual(tdb_minus_tt_at(tt), tdb_minus_tt(julian_centuries_tt(tt)))

    def test_refuses_other_scale_and_epoch(self) -> None:
        """A UTC stamp or a stamp on another epoch is refused.

        References:
            [EQ-MEAS-TIME-020]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            julian_centuries_tt(TimeStamp(1.0e9, TimeScale.UTC, NTP_EPOCH))
        with self.assertRaises(ValueError):
            julian_centuries_tt(TimeStamp(1.0e9, TimeScale.TT, "other epoch"))
        with self.assertRaises(ValueError):
            tdb_minus_tt(float("nan"))


class Ut1FromTable(unittest.TestCase):
    """UT1 - UTC from a caller-supplied table [EQ-MEAS-TIME-021]."""

    def test_bulletin_a_rows_reproduced_at_their_own_dates(self) -> None:
        """Each copied row is returned exactly at 00:00:00 UTC of its day.

        References:
            [EQ-MEAS-TIME-021], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        table = bulletin_table()
        for mjd, value, error in BULLETIN_ROWS:
            reading = mjd_calendar(mjd)
            self.assertEqual(table.ut1_minus_utc(reading), float(value))
            self.assertEqual(table.ut1_minus_utc_uncertainty(reading), float(error))

    def test_bulletin_a_rows_dates_match_the_printed_calendar(self) -> None:
        """MJD 61364 is 2026-11-20 and MJD 61370 is 2026-11-26 as printed.

        References:
            [EQ-MEAS-TIME-021], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        self.assertEqual(mjd_calendar(61364).day, date(2026, 11, 20))
        self.assertEqual(mjd_calendar(61370).day, date(2026, 11, 26))
        self.assertEqual(mjd_of_utc(mjd_calendar(61366, 3600.5)), (61366, 3600.5))

    def test_linear_interpolation_equals_exact_rational_formula(self) -> None:
        """Between rows the value is ``(1-w) x_k + w x_(k+1)``, exactly.

        References:
            [EQ-MEAS-TIME-021].

        """
        table = bulletin_table()
        for k in range(len(BULLETIN_ROWS) - 1):
            x0 = Fraction(BULLETIN_ROWS[k][1])
            x1 = Fraction(BULLETIN_ROWS[k + 1][1])
            for seconds in (1.0, 21600.0, 43200.0, 80000.0, 86399.5):
                w = Fraction(seconds) / 86400
                expected = (1 - w) * x0 + w * x1
                got = table.ut1_minus_utc(mjd_calendar(BULLETIN_ROWS[k][0], seconds))
                self.assertLess(abs(Fraction(got) - expected), Fraction(1, 10**14))

    def test_midpoint_is_the_mean_of_neighbours(self) -> None:
        """At noon the value is the mean of the two printed rows.

        References:
            [EQ-MEAS-TIME-021].

        """
        value = bulletin_table().ut1_minus_utc(mjd_calendar(61369, 43200.0))
        self.assertAlmostEqual(value, (-0.084020 + -0.084960) / 2.0, places=15)

    def test_dut1_printed_in_the_bulletin_is_the_rounded_value(self) -> None:
        """``DUT1 = -0.1`` is the 0.1 s rounding of every printed row.

        The bulletin prints "DUT1 = -0.1 seconds beginning 29 October 2026"
        (lines 16 to 18); the seven rows round to it.

        References:
            [EQ-MEAS-TIME-021], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        for _, value, _ in BULLETIN_ROWS:
            self.assertEqual(round(float(value), 1), -0.1)

    def test_bulletin_tai_minus_utc_37_and_tt_offset(self) -> None:
        """``TAI-UTC = 37 s`` on MJD 61371 and ``TT = TAI + 32.184 s``.

        References:
            [EQ-MEAS-TIME-010], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        self.assertEqual(tai_minus_utc(mjd_calendar(61371).day), 37.0)
        self.assertEqual(tai_minus_utc(mjd_calendar(61364).day), 37.0)
        tai = TimeStamp(1.0e9, TimeScale.TAI, NTP_EPOCH)
        shifted = convert_scale(tai, TimeScale.TT).seconds - 1.0e9
        self.assertAlmostEqual(shifted, 32.184, delta=1e-6)

    def test_refusal_outside_the_table(self) -> None:
        """Before the first day, after the last day and past it are refused.

        References:
            [EQ-MEAS-TIME-021]. No mathematical equation is evaluated.

        """
        table = bulletin_table()
        with self.assertRaisesRegex(ValueError, "outside"):
            table.ut1_minus_utc(mjd_calendar(61363, 86399.0))
        with self.assertRaisesRegex(ValueError, "outside"):
            table.ut1_minus_utc(mjd_calendar(61371))
        with self.assertRaisesRegex(ValueError, "after the last"):
            table.ut1_minus_utc(mjd_calendar(61370, 1.0))
        # the last row itself, at 00:00:00, is inside
        self.assertEqual(table.ut1_minus_utc(mjd_calendar(61370)), -0.084960)

    def test_refusal_across_a_leap_second(self) -> None:
        """The interval 2016-12-31 to 2017-01-01 holds the 37th leap second.

        The shipped list steps from 36 s to 37 s at 2017-01-01; a reading
        between those rows, and the second 60 itself, are refused, while the
        rows' own values and the days on either side are served.

        References:
            [EQ-MEAS-TIME-021], [EQ-MEAS-TIME-010].

        """
        mjd = (date(2016, 12, 31) - date(1858, 11, 17)).days
        table = Ut1UtcTable((mjd - 1, mjd, mjd + 1, mjd + 2), (0.1, 0.2, -0.8, -0.7))
        with self.assertRaisesRegex(ValueError, "leap second"):
            table.ut1_minus_utc(mjd_calendar(mjd, 43200.0))
        with self.assertRaisesRegex(ValueError, "leap second"):
            table.ut1_minus_utc(UtcCalendar(date(2016, 12, 31), 23, 59, 60, 0.5))
        self.assertEqual(table.ut1_minus_utc(mjd_calendar(mjd)), 0.2)
        self.assertEqual(table.ut1_minus_utc(mjd_calendar(mjd + 1)), -0.8)
        self.assertAlmostEqual(
            table.ut1_minus_utc(mjd_calendar(mjd - 1, 43200.0)), 0.15, places=15
        )
        self.assertAlmostEqual(
            table.ut1_minus_utc(mjd_calendar(mjd + 1, 43200.0)), -0.75, places=15
        )

    def test_refusal_of_a_wide_gap_and_of_an_expired_leap_list(self) -> None:
        """Rows two days apart need ``max_gap_days = 2``; the list expires.

        References:
            [EQ-MEAS-TIME-021], [EQ-MEAS-TIME-010].

        """
        wide = Ut1UtcTable((61364, 61366), (0.0, 0.2))
        with self.assertRaisesRegex(ValueError, "further apart"):
            wide.ut1_minus_utc(mjd_calendar(61364, 43200.0))
        allowed = Ut1UtcTable((61364, 61366), (0.0, 0.2), max_gap_days=2)
        self.assertAlmostEqual(
            allowed.ut1_minus_utc(mjd_calendar(61365)), 0.1, places=15
        )
        expiry = (date(2027, 6, 28) - date(1858, 11, 17)).days
        late = Ut1UtcTable((expiry - 2, expiry), (0.0, 0.0), max_gap_days=2)
        with self.assertRaises(ValueError):
            late.ut1_minus_utc(mjd_calendar(expiry - 2, 43200.0))

    def test_table_validation(self) -> None:
        """Ragged, unordered, negative-error and empty tables are refused.

        References:
            [EQ-MEAS-TIME-021]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            Ut1UtcTable((), ())
        with self.assertRaises(ValueError):
            Ut1UtcTable((1, 2), (0.0,))
        with self.assertRaises(ValueError):
            Ut1UtcTable((2, 2), (0.0, 0.0))
        with self.assertRaises(ValueError):
            Ut1UtcTable((1, 2), (0.0, 0.0), (0.1, -0.1))
        with self.assertRaises(ValueError):
            Ut1UtcTable((1, 2), (0.0, 0.0), max_gap_days=0)
        with self.assertRaises(ValueError):
            bulletin_table(with_errors=False).ut1_minus_utc_uncertainty(
                mjd_calendar(61364)
            )
        with self.assertRaises(ValueError):
            bulletin_table().ut1_minus_utc_uncertainty(
                mjd_calendar(61364, 1.0), correlation=1.5
            )

    def test_delta_t_by_both_routes(self) -> None:
        """``UT1 = UTC + x`` and ``UT1 = TT - dT`` agree; dT = 69.26896 s.

        For 2026-11-26 00:00 UTC the printed ``x = -0.084960`` and
        ``AT = 37`` give ``dT = 32.184 + 37 + 0.084960 = 69.26896``.

        References:
            [EQ-MEAS-TIME-021], [REF-KAPLAN-USNO-C179-2005] (eq. 2.9).

        """
        self.assertAlmostEqual(delta_t_seconds(-0.084960, 37.0), 69.26896, delta=1e-12)
        table = bulletin_table()
        for mjd, seconds in ((61370, 0.0), (61367, 30000.25)):
            reading = mjd_calendar(mjd, seconds)
            chain = utc_to_earth_time(reading, table)
            utc_ntp = date_to_ntp(reading.day) + seconds
            self.assertLess(
                abs((chain.tt.seconds - chain.delta_t) - utc_ntp - chain.ut1_minus_utc),
                1e-6,
            )


class BulletinPrediction(unittest.TestCase):
    """The printed prediction formula [EQ-MEAS-TIME-022]."""

    def test_printed_constants(self) -> None:
        """The constants are those of line 89 of the bulletin.

        References:
            [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        self.assertEqual(BULLETIN_A_PREDICTION, BulletinAPrediction())
        self.assertEqual(BULLETIN_A_PREDICTION.constant, -0.1341)
        self.assertEqual(BULLETIN_A_PREDICTION.slope, -0.00052)
        self.assertEqual(BULLETIN_A_PREDICTION.mjd_reference, 61377.0)

    def test_ut2_minus_ut1_series(self) -> None:
        """The four-term series is periodic in T and bounded by 0.0343 s.

        References:
            [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        bound = math.hypot(0.022, 0.012) + math.hypot(0.006, 0.007)
        values = [ut2_minus_ut1(k / 1000.0) for k in range(1000)]
        self.assertLessEqual(max(abs(v) for v in values), bound)
        self.assertLess(abs(ut2_minus_ut1(0.3) - ut2_minus_ut1(2026.3)), 1e-9)
        t = 0.125
        a = 2 * math.pi * t
        self.assertAlmostEqual(
            ut2_minus_ut1(t),
            0.022 * math.sin(a)
            - 0.012 * math.cos(a)
            - 0.006 * math.sin(2 * a)
            + 0.007 * math.cos(2 * a),
            places=15,
        )

    def test_formula_does_not_reproduce_the_printed_predictions(self) -> None:
        """The bulletin says so, and the printed rows confirm it.

        The text (lines 84 and 85) reads: the formulas "will not reproduce the
        predictions given below, but may be used to extend the predictions".
        The task asked for a reproduction at half a unit; it is not possible:
        at the six copied rows the formula differs by 0.031, 0.028, 0.025,
        0.012, 0.025 and 0.021 s. For MJD 61371 no value of the Besselian
        year reproduces the printed -0.08587, because the formula would need
        ``UT2 - UT1 = -0.04511`` s while the series never goes below
        -0.0343 s, so the discrepancy is not a convention of ``T``.

        References:
            [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26].

        """
        gaps = []
        for mjd, text in BULLETIN_PREDICTED:
            gap = bulletin_a_ut1_minus_utc(float(mjd)) - float(text)
            gaps.append(abs(gap))
            self.assertGreater(abs(gap), half_unit(text))
        self.assertGreater(min(gaps), 0.010)
        self.assertLess(max(gaps), 0.040)
        # the value of UT2-UT1 that the first row would need, and its range
        needed = (
            BULLETIN_A_PREDICTION.constant
            + BULLETIN_A_PREDICTION.slope * (61371 - 61377)
            - float("-0.08587")
        )
        self.assertAlmostEqual(needed, -0.04511, places=12)
        lowest = min(ut2_minus_ut1(k / 20000.0) for k in range(20000))
        self.assertGreater(lowest, -0.0343)
        self.assertLess(needed, lowest - 0.01)

    def test_formula_is_linear_trend_minus_ut2(self) -> None:
        """At the reference day the value is the constant minus ``UT2 - UT1``.

        References:
            [EQ-MEAS-TIME-022].

        """
        v = bulletin_a_ut1_minus_utc(61377.0)
        self.assertAlmostEqual(v, -0.1341 - ut2_minus_ut1(besselian_year(61377.0)), 15)
        far = bulletin_a_ut1_minus_utc(61377.0 + 1000.0)
        self.assertLess(abs(far - (-0.1341 - 0.52)), 0.04)
        with self.assertRaises(ValueError):
            bulletin_a_ut1_minus_utc(float("inf"))


class EarthRotationAngle(unittest.TestCase):
    """Eqs. (2.10) and (2.11) [EQ-MEAS-TIME-023]."""

    def test_value_at_j2000_noon_ut1(self) -> None:
        """At 2000-01-01 12:00 UT1 the angle is 0.7790572732640 rotations.

        References:
            [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

        """
        epoch = ut1_epoch(UtcCalendar(date(2000, 1, 1), 12, 0, 0), 0.0)
        self.assertEqual((epoch.whole, epoch.fraction), (0, 0.0))
        for form in ("eq2.10", "eq2.11"):
            self.assertLess(
                abs(earth_rotation_angle(epoch, form=form) - 0.7790572732640), 1e-15
            )

    def test_two_forms_agree_and_match_exact_rational_arithmetic(self) -> None:
        """Eqs. (2.10) and (2.11) agree; both match the rational value.

        The exact reference is evaluated from the printed decimals with
        ``Fraction``. The first form loses about 1e-12 rotations to the
        product of the rate with a large day count; the second is the one the
        circular recommends.

        References:
            [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

        """
        rng = random.Random(20261203)
        worst_a = worst_b = 0.0
        for _ in range(300):
            whole = rng.randint(-3000, 12000)
            epoch = Ut1Epoch(whole, rng.random())
            exact = exact_era(epoch)
            a = earth_rotation_angle(epoch, form="eq2.11")
            b = earth_rotation_angle(epoch, form="eq2.10")
            self.assertTrue(0.0 <= a < 1.0 and 0.0 <= b < 1.0)
            worst_a = max(worst_a, circular_gap(a, float(exact)))
            worst_b = max(worst_b, circular_gap(b, float(exact)))
        self.assertLess(worst_a, 2e-13)
        self.assertLess(worst_b, 2e-11)

    def test_one_ut1_day_advances_by_the_printed_fraction(self) -> None:
        """A day later the angle gains ``0.00273781191135448`` rotations.

        References:
            [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

        """
        for whole in (0, 5000, 9825):
            for fraction in (0.0, 0.25, 0.9999):
                a = earth_rotation_angle(Ut1Epoch(whole, fraction))
                b = earth_rotation_angle(Ut1Epoch(whole + 1, fraction))
                self.assertLess(circular_gap(b - a, 0.00273781191135448), 1e-13)

    def test_ut1_epoch_of_a_utc_reading(self) -> None:
        """2026-11-25 12:00 UTC with UT1-UTC = -0.08449 s: DU = 9825 - 0.08449/86400.

        References:
            [EQ-MEAS-TIME-021], [REF-KAPLAN-USNO-C179-2005] (eq. 2.7).

        """
        epoch = ut1_epoch(UtcCalendar(date(2026, 11, 25), 12, 0, 0), -0.08449)
        # JD(UTC) = 2461370.0 on that day: date.toordinal() + 1721424.5 + 0.5
        jd = date(2026, 11, 25).toordinal() + 1721424.5 + 0.5
        self.assertEqual(jd - 2451545.0, 9825.0)
        expected = Fraction(9825) - Fraction("0.08449") / 86400
        got = Fraction(epoch.whole) + Fraction(epoch.fraction)
        self.assertLess(abs(got - expected), Fraction(1, 10**13))
        with self.assertRaises(ValueError):
            Ut1Epoch(0, 1.0)
        with self.assertRaises(ValueError):
            earth_rotation_angle(Ut1Epoch(0, 0.5), form="other")


class SiderealTime(unittest.TestCase):
    """Eq. (2.12) [EQ-MEAS-TIME-024]."""

    def test_gmst_at_j2000_noon(self) -> None:
        """At ``T = 0`` and ``theta = 0.7790572732640``: 67310.54937707 s.

        ``86400 * 0.7790572732640 + 0.014506 / 15``, computed here with exact
        rationals; the circular prints no numerical value of GMST.

        References:
            [EQ-MEAS-TIME-024], [REF-KAPLAN-USNO-C179-2005] (eq. 2.12).

        """
        epoch = Ut1Epoch(0, 0.0)
        exact = (
            Fraction(86400) * Fraction("0.7790572732640") + Fraction("0.014506") / 15
        )
        got = greenwich_mean_sidereal_time(epoch, 0.0)
        self.assertLess(abs(Fraction(got) - exact), Fraction(1, 10**8))

    def test_gmst_matches_exact_rational_evaluation(self) -> None:
        """Random epochs and ``T`` agree with the rational evaluation of (2.12).

        References:
            [EQ-MEAS-TIME-024], [REF-KAPLAN-USNO-C179-2005] (eq. 2.12).

        """
        coefficients = tuple(
            Fraction(c)
            for c in (
                "0.014506",
                "4612.156534",
                "1.3915817",
                "-0.00000044",
                "-0.000029956",
                "-0.0000000368",
            )
        )
        rng = random.Random(7)
        for _ in range(100):
            epoch = Ut1Epoch(rng.randint(-5000, 12000), rng.random())
            t = rng.uniform(-0.5, 0.5)
            theta = exact_era(epoch)
            poly = sum(
                (c * Fraction(t) ** k for k, c in enumerate(coefficients)), Fraction(0)
            )
            exact = 86400 * theta + poly / 15
            exact -= 86400 * (exact.numerator // exact.denominator // 86400)
            got = greenwich_mean_sidereal_time(epoch, t)
            self.assertTrue(0.0 <= got < 86400.0)
            self.assertLess(abs(Fraction(got) - exact), Fraction(1, 10**7))

    def test_sidereal_day_gain_of_one_ut1_day(self) -> None:
        """With ``T`` fixed, a UT1 day adds ``86400 * 0.00273781191135448`` s.

        That is 236.5469491 s, the daily gain of sidereal time over solar
        time (derived from the printed rate; exactly 236.54694914102708).

        References:
            [EQ-MEAS-TIME-024], [REF-KAPLAN-USNO-C179-2005].

        """
        a = greenwich_mean_sidereal_time(Ut1Epoch(9000, 0.3), 0.2698)
        b = greenwich_mean_sidereal_time(Ut1Epoch(9001, 0.3), 0.2698)
        gain = (b - a) % 86400.0
        self.assertLess(abs(gain - 86400.0 * 0.00273781191135448), 1e-8)
        self.assertLess(abs(gain - 236.5469491), 1e-6)

    def test_polynomial_part_without_wrapping(self) -> None:
        """The unwrapped difference between two ``T`` is the polynomial gap / 15.

        References:
            [EQ-MEAS-TIME-024].

        """
        epoch = Ut1Epoch(1234, 0.5)
        a = greenwich_mean_sidereal_time(epoch, 0.0, wrap=False)
        b = greenwich_mean_sidereal_time(epoch, 1.0, wrap=False)
        gap = (4612.156534 + 1.3915817 - 0.00000044 - 0.000029956 - 0.0000000368) / 15.0
        self.assertLess(abs((b - a) - gap), 1e-8)
        with self.assertRaises(ValueError):
            greenwich_mean_sidereal_time(epoch, float("nan"))


class UncertaintyPropagation(unittest.TestCase):
    """Variance of the interpolated value and of the angle [EQ-MEAS-TIME-025]."""

    def test_interpolated_uncertainty_closed_form(self) -> None:
        """``u^2 = (1-w)^2 u0^2 + w^2 u1^2 + 2 rho w (1-w) u0 u1``.

        References:
            [EQ-MEAS-TIME-025].

        """
        table = bulletin_table()
        reading = mjd_calendar(61369, 21600.0)  # w = 0.25
        u0, u1, w = 0.000011, 0.000017, 0.25
        independent = math.sqrt(((1 - w) * u0) ** 2 + (w * u1) ** 2)
        self.assertLess(
            abs(table.ut1_minus_utc_uncertainty(reading) - independent), 1e-18
        )
        full = table.ut1_minus_utc_uncertainty(reading, correlation=1.0)
        self.assertLess(abs(full - ((1 - w) * u0 + w * u1)), 1e-18)
        self.assertGreater(full, independent)

    def test_interpolated_uncertainty_against_simulation(self) -> None:
        """A seeded draw of correlated node errors reproduces the formula.

        The standard deviation of ``(1-w) e0 + w e1`` for normal ``e`` with
        correlation 0.6 is compared within four standard errors
        (``sigma / sqrt(2 N)``) of the closed form.

        References:
            [EQ-MEAS-TIME-025].

        """
        table = bulletin_table()
        reading = mjd_calendar(61366, 64800.0)  # w = 0.75
        rho = 0.6
        formula = table.ut1_minus_utc_uncertainty(reading, correlation=rho)
        u0, u1, w = 0.000010, 0.000013, 0.75
        rng = random.Random(11)
        n = 200_000
        draws = []
        for _ in range(n):
            z0, z1 = rng.gauss(0, 1), rng.gauss(0, 1)
            e0 = u0 * z0
            e1 = u1 * (rho * z0 + math.sqrt(1 - rho * rho) * z1)
            draws.append((1 - w) * e0 + w * e1)
        mean = sum(draws) / n
        sd = math.sqrt(sum((d - mean) ** 2 for d in draws) / (n - 1))
        self.assertLess(abs(sd - formula), 4.0 * formula / math.sqrt(2.0 * n))

    def test_angle_uncertainty_is_omega_times_input(self) -> None:
        """``u(theta) = omega u(x)``, against central differences.

        References:
            [EQ-MEAS-TIME-026].

        """
        reading = UtcCalendar(date(2026, 11, 25), 12, 0, 0)
        x, h = -0.08449, 1e-3
        plus = 2 * math.pi * earth_rotation_angle(ut1_epoch(reading, x + h))
        minus = 2 * math.pi * earth_rotation_angle(ut1_epoch(reading, x - h))
        slope = (plus - minus) / (2 * h)
        self.assertLess(abs(slope / earth_angular_velocity() - 1.0), 1e-6)
        self.assertEqual(
            earth_rotation_angle_uncertainty(1e-5), earth_angular_velocity() * 1e-5
        )
        with self.assertRaises(ValueError):
            earth_rotation_angle_uncertainty(-1.0)

    def test_angle_uncertainty_against_simulation(self) -> None:
        """A seeded draw of ``UT1 - UTC`` gives the standard deviation of the angle.

        With ``u = 1e-3 s`` the angle's standard deviation is
        ``7.292e-8 rad``; four standard errors of the sample deviation are
        allowed.

        References:
            [EQ-MEAS-TIME-026].

        """
        reading = UtcCalendar(date(2026, 11, 25), 12, 0, 0)
        u = 1e-3
        rng = random.Random(5)
        n = 20_000
        angles = []
        for _ in range(n):
            x = -0.08449 + rng.gauss(0.0, u)
            angles.append(2 * math.pi * earth_rotation_angle(ut1_epoch(reading, x)))
        mean = sum(angles) / n
        sd = math.sqrt(sum((a - mean) ** 2 for a in angles) / (n - 1))
        expected = earth_rotation_angle_uncertainty(u)
        self.assertLess(abs(sd - expected), 4.0 * expected / math.sqrt(2.0 * n))


class Chain(unittest.TestCase):
    """UTC to TAI, TT, TDB and to UT1 and the angle [EQ-MEAS-TIME-026]."""

    def test_chain_values_for_the_bulletin_day(self) -> None:
        """2026-11-25 12:00 UTC: TAI +37, TT +32.184, TDB from (2.6), ERA direct.

        References:
            [EQ-MEAS-TIME-020], [EQ-MEAS-TIME-021], [EQ-MEAS-TIME-023],
            [EQ-MEAS-TIME-026].

        """
        reading = UtcCalendar(date(2026, 11, 25), 12, 0, 0)
        chain = utc_to_earth_time(reading, bulletin_table())
        utc_ntp = date_to_ntp(reading.day) + 43200.0
        self.assertEqual(chain.tai.seconds, utc_ntp + 37.0)
        self.assertEqual(chain.tt.seconds, utc_ntp + 37.0 + 32.184)
        self.assertEqual(chain.tt.scale, TimeScale.TT)
        self.assertEqual(chain.tdb_minus_tt, tdb_minus_tt_at(chain.tt))
        self.assertEqual(chain.tdb_seconds, chain.tt.seconds + chain.tdb_minus_tt)
        # UT1 - UTC at w = 0.5 between MJD 61369 (-0.084020) and 61370 (-0.084960)
        self.assertAlmostEqual(chain.ut1_minus_utc, -0.08449, places=15)
        self.assertAlmostEqual(chain.delta_t, 32.184 + 37.0 + 0.08449, places=6)
        self.assertEqual(
            chain.era_rotations, earth_rotation_angle(ut1_epoch(reading, -0.08449))
        )
        self.assertAlmostEqual(chain.era_radians, 2 * math.pi * chain.era_rotations)
        self.assertIsNotNone(chain.u_era_radians)
        expected_u = earth_angular_velocity() * math.hypot(
            0.5 * 0.000011, 0.5 * 0.000017
        )
        assert chain.u_era_radians is not None
        self.assertLess(abs(chain.u_era_radians - expected_u), 1e-18)

    def test_chain_without_table_errors_has_no_uncertainty(self) -> None:
        """A table without errors gives ``None`` for both uncertainties.

        References:
            [EQ-MEAS-TIME-026].

        """
        chain = utc_to_earth_time(mjd_calendar(61366), bulletin_table(False))
        self.assertIsNone(chain.u_ut1_minus_utc)
        self.assertIsNone(chain.u_era_radians)

    def test_chain_refusals(self) -> None:
        """The second 60, a reading outside the table and an expired list.

        References:
            [EQ-MEAS-TIME-021]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            utc_to_earth_time(
                UtcCalendar(date(2016, 12, 31), 23, 59, 60, 0.0), bulletin_table()
            )
        with self.assertRaises(ValueError):
            utc_to_earth_time(mjd_calendar(61380), bulletin_table())
        self.assertIsInstance(IANA_LEAP_SECOND_TABLE, LeapSecondTable)


if __name__ == "__main__":
    unittest.main()
