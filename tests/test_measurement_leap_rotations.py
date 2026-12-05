"""Tests for the shipped leap-second table, calendar strings and rotations.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for these functions, so no fixture ID is cited. The oracle of
the leap-second tests is the IANA copy of the IERS list, whose rows are
transcribed below from the printed file (NTP seconds, ``TAI - UTC`` and the
date in clear); the values are integers, so they are compared exactly. The
rotation identities are derived in the library and checked here by an
independent route: composing matrices built from elementary rotations,
enumerating cases, and a seeded Monte Carlo run compared within a few
standard errors. Analytic values are compared at relative 1e-12.

References:
    [EQ-MEAS-TIME-010], [EQ-MEAS-TIME-011], [EQ-MEAS-TIME-012],
    [EQ-MEAS-TIME-013], [EQ-MEAS-TIME-014], [EQ-MEAS-TIME-015],
    [EQ-MEAS-TIME-016].

"""

from __future__ import annotations

import math
import random
import unittest
from datetime import date

from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    IANA_LEAP_SECOND_TABLE,
    LEAP_LIST_EXPIRES_NTP,
    LEAP_LIST_LAST_UPDATE_NTP,
    LEAP_LIST_PRINTED_HASH,
    NTP_EPOCH,
    FramedVector,
    FrameGraph,
    FrameRotation,
    LeapSecondTable,
    Quaternion,
    UtcCalendar,
    convert_scale,
    date_to_ntp,
    leap_list_hash,
    ntp_to_date,
    parse_iso8601_utc,
    rotate_with_attitude_uncertainty,
    rotation_to_quaternion,
    tai_minus_utc,
    tai_to_utc_calendar,
    utc_calendar_to_tai,
    utc_text_to_tai,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose

# Rows of the printed list: NTP seconds, TAI - UTC, day, month, year.
PRINTED_ROWS = (
    (2272060800, 10, 1, 1, 1972),
    (2287785600, 11, 1, 7, 1972),
    (2303683200, 12, 1, 1, 1973),
    (2335219200, 13, 1, 1, 1974),
    (2366755200, 14, 1, 1, 1975),
    (2398291200, 15, 1, 1, 1976),
    (2429913600, 16, 1, 1, 1977),
    (2461449600, 17, 1, 1, 1978),
    (2492985600, 18, 1, 1, 1979),
    (2524521600, 19, 1, 1, 1980),
    (2571782400, 20, 1, 7, 1981),
    (2603318400, 21, 1, 7, 1982),
    (2634854400, 22, 1, 7, 1983),
    (2698012800, 23, 1, 7, 1985),
    (2776982400, 24, 1, 1, 1988),
    (2840140800, 25, 1, 1, 1990),
    (2871676800, 26, 1, 1, 1991),
    (2918937600, 27, 1, 7, 1992),
    (2950473600, 28, 1, 7, 1993),
    (2982009600, 29, 1, 7, 1994),
    (3029443200, 30, 1, 1, 1996),
    (3076704000, 31, 1, 7, 1997),
    (3124137600, 32, 1, 1, 1999),
    (3345062400, 33, 1, 1, 2006),
    (3439756800, 34, 1, 1, 2009),
    (3550089600, 35, 1, 7, 2012),
    (3644697600, 36, 1, 7, 2015),
    (3692217600, 37, 1, 1, 2017),
)
PRINTED_HASH = "a9bad145 84c31c70 758402aa b37bfd54 5923836a"


def mat_close(
    a: tuple[tuple[float, ...], ...], b: tuple[tuple[float, ...], ...]
) -> float:
    """Return the largest absolute entry of ``a - b``.

    Args:
        a: First matrix.
        b: Second matrix.

    Returns:
        The maximum absolute difference.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """
    return max(
        abs(p - q)
        for r1, r2 in zip(a, b, strict=True)
        for p, q in zip(r1, r2, strict=True)
    )


class ShippedTable(unittest.TestCase):
    """The shipped list reproduces the printed file [EQ-MEAS-TIME-010]."""

    def test_src_leap_list_every_row(self) -> None:
        """Each printed row: date, NTP seconds and TAI - UTC at and before.

        References:
            [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

        """
        self.assertEqual(len(IANA_LEAP_SECOND_TABLE.entries), len(PRINTED_ROWS))
        for index, (ntp, dtai, day, month, year) in enumerate(PRINTED_ROWS):
            step_day = date(year, month, day)
            self.assertEqual(date_to_ntp(step_day), ntp)
            self.assertEqual(ntp_to_date(ntp), step_day)
            self.assertEqual(IANA_LEAP_SECOND_TABLE.entries[index], (ntp, dtai))
            self.assertEqual(tai_minus_utc(step_day), dtai)
            self.assertEqual(
                IANA_LEAP_SECOND_TABLE.utc_to_tai_offset(float(ntp) + 1.5), dtai
            )
            if index:
                # the last second of the previous day still has the old offset
                self.assertEqual(
                    IANA_LEAP_SECOND_TABLE.utc_to_tai_offset(ntp - 0.5),
                    PRINTED_ROWS[index - 1][1],
                )

    def test_src_leap_list_37_seconds_since_2017(self) -> None:
        """TAI - UTC is 37 s from 2017-01-01 to the day before the expiry.

        References:
            [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

        """
        for day in (date(2017, 1, 1), date(2020, 2, 29), date(2027, 6, 27)):
            self.assertEqual(tai_minus_utc(day), 37.0)

    def test_src_leap_list_expiry_and_dates_before_1972(self) -> None:
        """The printed expiry 2027-06-28 and the start 1972 bound the validity.

        References:
            [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

        """
        self.assertEqual(ntp_to_date(LEAP_LIST_EXPIRES_NTP), date(2027, 6, 28))
        self.assertEqual(LEAP_LIST_EXPIRES_NTP, 4023129600)
        self.assertEqual(LEAP_LIST_LAST_UPDATE_NTP, 3992312697)
        with self.assertRaises(ValueError):
            tai_minus_utc(date(2027, 6, 28))
        with self.assertRaises(ValueError):
            tai_minus_utc(date(2030, 1, 1))
        with self.assertRaises(ValueError):
            tai_minus_utc(date(1971, 12, 31))
        with self.assertRaises(ValueError):
            utc_text_to_tai("2027-07-01T00:00:00Z")

    def test_src_leap_list_printed_hash(self) -> None:
        """The recomputed digest equals the printed ``#h`` line.

        References:
            [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

        """
        self.assertEqual(LEAP_LIST_PRINTED_HASH, PRINTED_HASH)
        self.assertEqual(leap_list_hash(), PRINTED_HASH)
        self.assertNotEqual(leap_list_hash(last_update_ntp=3992312698), PRINTED_HASH)

    def test_src_leap_list_equals_caller_supplied_table(self) -> None:
        """A table built by hand from the printed rows gives the same answers.

        References:
            [EQ-MEAS-TIME-010], [EQ-MEAS-TIME-003]. No mathematical equation
            is evaluated.

        """
        own = LeapSecondTable(
            NTP_EPOCH,
            tuple((float(r[0]), float(r[1])) for r in PRINTED_ROWS),
            float(LEAP_LIST_EXPIRES_NTP - 1),
        )
        for text, tai_offset in (
            ("1972-01-01T00:00:00Z", 10.0),
            ("1999-12-31T12:00:00Z", 32.0),
            ("2016-12-31T23:59:59Z", 36.0),
            ("2017-01-01T00:00:00Z", 37.0),
            ("2024-05-05T01:02:03Z", 37.0),
        ):
            cal = parse_iso8601_utc(text)
            utc = TimeStamp(
                float(
                    date_to_ntp(cal.day)
                    + cal.hour * 3600
                    + cal.minute * 60
                    + cal.second
                ),
                TimeScale.UTC,
                NTP_EPOCH,
            )
            via_own = convert_scale(utc, TimeScale.TAI, table=own)
            via_ship = convert_scale(utc, TimeScale.TAI, table=IANA_LEAP_SECOND_TABLE)
            self.assertEqual(via_own, via_ship)
            self.assertEqual(via_own.seconds - utc.seconds, tai_offset)
            self.assertEqual(utc_text_to_tai(text), via_ship)
            back = convert_scale(via_ship, TimeScale.UTC, table=own)
            self.assertEqual(back, utc)


class CalendarStrings(unittest.TestCase):
    """ISO 8601 UTC strings and the second 60 [EQ-MEAS-TIME-012]."""

    def test_leap_second_is_between_neighbours(self) -> None:
        """23:59:59, 23:59:60 and 00:00:00 are consecutive TAI seconds.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        a = utc_text_to_tai("2016-12-31T23:59:59Z").seconds
        b = utc_text_to_tai("2016-12-31T23:59:60Z").seconds
        c = utc_text_to_tai("2017-01-01T00:00:00Z").seconds
        self.assertEqual((b - a, c - b), (1.0, 1.0))
        half = utc_text_to_tai("2016-12-31T23:59:60.5Z").seconds
        self.assertAlmostEqual(half - b, 0.5, delta=1e-5)
        self.assertEqual(c, date_to_ntp(date(2017, 1, 1)) + 37.0)

    def test_second_sixty_only_on_leap_days(self) -> None:
        """Every printed step has its 23:59:60 on the day before; others refuse.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        leap_days = set()
        for _, _, day, month, year in PRINTED_ROWS[1:]:
            end = date.fromordinal(date(year, month, day).toordinal() - 1)
            leap_days.add(end)
            cal = parse_iso8601_utc(f"{end.isoformat()}T23:59:60Z")
            self.assertEqual(cal.second, 60)
        self.assertEqual(len(leap_days), 27)
        for text in (
            "2016-12-30T23:59:60Z",
            "2016-06-30T23:59:60Z",
            "2017-12-31T23:59:60Z",
            "1972-01-01T23:59:60Z",
            "2016-12-31T12:00:60Z",
            "2016-12-31T23:58:60Z",
        ):
            with self.assertRaises(ValueError, msg=text):
                parse_iso8601_utc(text)
        with self.assertRaises(ValueError):
            parse_iso8601_utc("2016-12-31T23:59:60Z", None)

    def test_local_time_and_other_offsets_are_refused(self) -> None:
        """A time without an offset or with a non-zero offset is an error.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        with self.assertRaisesRegex(ValueError, "without an offset"):
            parse_iso8601_utc("2020-01-01T12:00:00")
        with self.assertRaisesRegex(ValueError, "not UTC"):
            parse_iso8601_utc("2020-01-01T12:00:00+02:00")
        with self.assertRaisesRegex(ValueError, "not UTC"):
            parse_iso8601_utc("2020-01-01T12:00:00-05")
        for text in (
            "2020-01-01 12:00:00Z",
            "2020-01-01T12:00Z",
            "2020-1-1T12:00:00Z",
            "2020-01-01T12:00:00z",
            "2020-01-01T24:00:00Z",
            "2020-02-30T00:00:00Z",
            "2020-01-01T12:60:00Z",
            "2020-01-01T25:00:00Z",
            "",
        ):
            with self.assertRaises(ValueError, msg=text):
                parse_iso8601_utc(text)
        for text in ("2020-01-01T12:00:00+00:00", "2020-01-01T12:00:00+0000"):
            self.assertEqual(
                parse_iso8601_utc(text), parse_iso8601_utc("2020-01-01T12:00:00Z")
            )
        with self.assertRaises(ValueError):
            parse_iso8601_utc(12)  # type: ignore[arg-type]

    def test_round_trip_through_tai(self) -> None:
        """UTC calendar to TAI and back, including the inserted second.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        for text in (
            "1972-06-30T23:59:60Z",
            "1972-07-01T00:00:00Z",
            "2012-06-30T23:59:59Z",
            "2012-06-30T23:59:60Z",
            "2016-12-31T23:59:60Z",
            "2016-12-31T23:59:60.25Z",
            "2021-03-04T05:06:07Z",
            "2027-06-27T23:59:59Z",
        ):
            cal = parse_iso8601_utc(text)
            stamp = utc_calendar_to_tai(cal)
            self.assertEqual(stamp.scale, TimeScale.TAI)
            back = tai_to_utc_calendar(stamp)
            self.assertEqual(
                (back.day, back.hour, back.minute, back.second),
                (cal.day, cal.hour, cal.minute, cal.second),
                msg=text,
            )
            self.assertAlmostEqual(back.fraction, cal.fraction, delta=2e-6)
        self.assertEqual(
            tai_to_utc_calendar(utc_text_to_tai("2016-12-31T23:59:60Z")).isoformat(),
            "2016-12-31T23:59:60Z",
        )
        with self.assertRaises(ValueError):
            tai_to_utc_calendar(TimeStamp(1.0, TimeScale.UTC, NTP_EPOCH))

    def test_calendar_validation(self) -> None:
        """Out-of-range fields of a calendar reading are refused.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        for args in ((24, 0, 0), (0, 60, 0), (0, 0, 61), (-1, 0, 0)):
            with self.assertRaises(ValueError):
                UtcCalendar(date(2020, 1, 1), *args)
        with self.assertRaises(ValueError):
            UtcCalendar(date(2020, 1, 1), 0, 0, 0, 1.0)
        self.assertEqual(
            UtcCalendar(date(2020, 1, 1), 1, 2, 3).isoformat(), "2020-01-01T01:02:03Z"
        )


class NegativeLeapSecond(unittest.TestCase):
    """A negative leap second in a synthetic table [EQ-MEAS-TIME-011]."""

    @staticmethod
    def table() -> LeapSecondTable:
        """Return a table whose offset drops from 10 to 9 s at UTC 1000.

        Returns:
            The synthetic table with ``allow_negative``.

        References:
            [EQ-MEAS-TIME-011]. No mathematical equation is evaluated.

        """
        return LeapSecondTable(
            "syn", ((0.0, 10.0), (1000.0, 9.0), (5000.0, 10.0)), 9000.0, True
        )

    def test_default_refuses_decrease(self) -> None:
        """Without the option a decreasing offset is still refused.

        References:
            [EQ-MEAS-TIME-011]. No mathematical equation is evaluated.

        """
        with self.assertRaises(ValueError):
            LeapSecondTable("syn", ((0.0, 10.0), (1000.0, 9.0)), 2000.0)
        with self.assertRaises(ValueError):
            LeapSecondTable("syn", ((0.0, 10.0), (0.5, 8.0)), 2000.0, True)

    def test_removed_second_is_refused_and_utc_jumps(self) -> None:
        """UTC [999, 1000) does not exist; TAI is continuous across the step.

        References:
            [EQ-MEAS-TIME-011]. No mathematical equation is evaluated.

        """
        t = self.table()
        self.assertEqual(t.utc_to_tai_offset(998.999), 10.0)
        self.assertEqual(t.utc_to_tai_offset(1000.0), 9.0)
        for bad in (999.0, 999.5, 999.999):
            with self.assertRaises(ValueError):
                t.utc_to_tai_offset(bad)
        # TAI 1008.999 is UTC 998.999 and TAI 1009 is UTC 1000: no TAI gap
        self.assertAlmostEqual(
            1008.999 - t.tai_to_utc_offset(1008.999), 998.999, places=9
        )
        self.assertEqual(1009.0 - t.tai_to_utc_offset(1009.0), 1000.0)
        self.assertEqual(t.tai_to_utc_offset(1008.0), 10.0)
        # TAI is the same on both sides of the removed second
        self.assertEqual(998.999 + 10.0, 1008.999)
        self.assertEqual(1000.0 + 9.0, 1009.0)
        for utc in (0.0, 500.0, 998.0, 1000.0, 1001.5, 4999.0, 5000.0, 8000.0):
            tai = utc + t.utc_to_tai_offset(utc)
            self.assertEqual(tai - t.tai_to_utc_offset(tai), utc)

    def test_conversion_and_calendar(self) -> None:
        """convert_scale uses the table; a day that ends early refuses 23:59:59.

        References:
            [EQ-MEAS-TIME-011]. No mathematical equation is evaluated.

        """
        stamp = TimeStamp(1000.0, TimeScale.UTC, "syn")
        self.assertEqual(
            convert_scale(stamp, TimeScale.TAI, table=self.table()).seconds, 1009.0
        )
        with self.assertRaises(ValueError):
            convert_scale(
                TimeStamp(999.5, TimeScale.UTC, "syn"),
                TimeScale.TAI,
                table=self.table(),
            )
        midnight = date_to_ntp(date(2030, 1, 1))
        neg = LeapSecondTable(
            NTP_EPOCH,
            ((float(midnight - 86400 * 400), 10.0), (float(midnight), 9.0)),
            float(midnight + 10**6),
            True,
        )
        with self.assertRaises(ValueError):
            parse_iso8601_utc("2029-12-31T23:59:59Z", neg)
        with self.assertRaises(ValueError):
            parse_iso8601_utc("2029-12-31T23:59:60Z", neg)
        ok = parse_iso8601_utc("2029-12-31T23:59:58Z", neg)
        nxt = parse_iso8601_utc("2030-01-01T00:00:00Z", neg)
        self.assertEqual(
            utc_calendar_to_tai(nxt, neg).seconds
            - utc_calendar_to_tai(ok, neg).seconds,
            1.0,
        )


def rot_matrix(axis: int, angle: float) -> tuple[tuple[float, ...], ...]:
    """Return an elementary rotation matrix built from sine and cosine.

    Args:
        axis: 0, 1 or 2.
        angle: Angle in radians.

    Returns:
        The 3 x 3 matrix.

    References:
        [EQ-MEAS-TIME-014]. No mathematical equation is evaluated.

    """
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))
    if axis == 1:
        return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))
    return ((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0))


def random_unit(rng: random.Random) -> Quaternion:
    """Return a seeded random unit quaternion.

    Args:
        rng: Seeded generator.

    Returns:
        A unit quaternion.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """
    return Quaternion(*(rng.gauss(0, 1) for _ in range(4))).normalized()


def det3(m: tuple[tuple[float, ...], ...]) -> float:
    """Return the determinant of a 3 x 3 matrix.

    Args:
        m: The matrix.

    Returns:
        Its determinant by cofactor expansion.

    References:
        [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

    """
    return (
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    )


class QuaternionAlgebra(unittest.TestCase):
    """Product, conjugate, rotation and matrix [EQ-MEAS-TIME-013]."""

    def test_unit_identities(self) -> None:
        """The identity q q* = 1, |pq| = |p||q|, R orthonormal with det 1 at 1e-12.

        References:
            [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

        """
        rng = random.Random(20)
        ident = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        for _ in range(50):
            p, q = random_unit(rng), random_unit(rng)
            one = q * q.conjugate()
            self.assertLess(
                max(abs(one.w - 1), abs(one.x), abs(one.y), abs(one.z)), 1e-12
            )
            self.assertAlmostEqual((p * q).norm(), 1.0, delta=1e-12)
            r = q.to_matrix()
            self.assertLess(mat_close(matmul(r, transpose(r)), ident), 1e-12)
            self.assertAlmostEqual(det3(r), 1.0, delta=1e-12)
            # (p q) rotates first by q then by p
            self.assertLess(
                mat_close((p * q).to_matrix(), matmul(p.to_matrix(), r)), 1e-12
            )
            prod = q * q.inverse()
            self.assertLess(
                max(abs(prod.w - 1), abs(prod.x), abs(prod.y), abs(prod.z)), 1e-12
            )

    def test_rotate_matches_matrix_and_axis_angle(self) -> None:
        """The identity q v q* = R v, and 90 degrees about z maps x to y exactly.

        References:
            [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

        """
        rng = random.Random(21)
        for _ in range(30):
            q = random_unit(rng)
            v = (rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1))
            direct = q.rotate(v)
            r = q.to_matrix()
            via = tuple(sum(r[i][j] * v[j] for j in range(3)) for i in range(3))
            for a, b in zip(direct, via, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-12)
            self.assertAlmostEqual(
                math.hypot(*direct), math.hypot(*v), delta=1e-12 * math.hypot(*v)
            )
        quarter = Quaternion.from_axis_angle((0.0, 0.0, 2.0), math.pi / 2)
        y = quarter.rotate((1.0, 0.0, 0.0))
        for got, want in zip(y, (0.0, 1.0, 0.0), strict=True):
            self.assertAlmostEqual(got, want, delta=1e-15)
        self.assertLess(
            mat_close(quarter.to_matrix(), rot_matrix(2, math.pi / 2)), 1e-15
        )
        ident = Quaternion.from_rotation_vector((0.0, 0.0, 0.0))
        self.assertEqual((ident.w, ident.x), (1.0, 0.0))
        rv = Quaternion.from_rotation_vector((0.0, 0.0, math.pi / 2))
        self.assertLess(mat_close(rv.to_matrix(), quarter.to_matrix()), 1e-15)

    def test_matrix_round_trip_all_branches(self) -> None:
        """R to q to R, with the largest component in each of the four slots.

        References:
            [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

        """
        cases = [Quaternion(1.0, 0, 0, 0)] + [
            Quaternion.from_axis_angle(axis, math.pi)
            for axis in ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))
        ]
        rng = random.Random(22)
        cases += [random_unit(rng) for _ in range(200)]
        for q in cases:
            r = q.to_matrix()
            back = rotation_to_quaternion(r)
            self.assertGreaterEqual(back.w, 0.0)
            self.assertLess(mat_close(back.to_matrix(), r), 1e-12)
            sign = 1.0 if q.w >= 0 else -1.0
            self.assertAlmostEqual(back.x, sign * q.x, delta=1e-9)
        with self.assertRaises(ValueError):
            rotation_to_quaternion(((1, 0, 0), (0, 1, 0), (0, 0, -1)))
        with self.assertRaises(ValueError):
            rotation_to_quaternion(((2, 0, 0), (0, 1, 0), (0, 0, 1)))
        with self.assertRaises(ValueError):
            rotation_to_quaternion(((1, 0), (0, 1)))

    def test_refusals(self) -> None:
        """Non-unit, zero and malformed inputs are refused.

        References:
            [EQ-MEAS-TIME-013]. No mathematical equation is evaluated.

        """
        with self.assertRaisesRegex(ValueError, "unit quaternion"):
            Quaternion(2.0, 0, 0, 0).rotate((1.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            Quaternion(2.0, 0, 0, 0).to_matrix()
        with self.assertRaises(ValueError):
            Quaternion(0, 0, 0, 0).normalized()
        with self.assertRaises(ValueError):
            Quaternion(0, 0, 0, 0).inverse()
        with self.assertRaises(ValueError):
            Quaternion.from_axis_angle((0.0, 0.0, 0.0), 1.0)
        with self.assertRaises(ValueError):
            Quaternion.from_axis_angle((1.0, 0.0), 1.0)
        with self.assertRaises(ValueError):
            Quaternion(math.nan, 0, 0, 0)
        scaled = Quaternion(3.0, 0.0, 0.0, 4.0)
        prod = scaled * scaled.inverse()
        self.assertAlmostEqual(prod.w, 1.0, delta=1e-15)
        self.assertAlmostEqual(abs(prod.z), 0.0, delta=1e-15)


class EulerAngles(unittest.TestCase):
    """Z-Y-X angles and the gimbal-lock refusal [EQ-MEAS-TIME-014]."""

    def test_matrix_is_rz_ry_rx(self) -> None:
        """The quaternion's matrix equals R_z R_y R_x built from sin and cos.

        References:
            [EQ-MEAS-TIME-014]. No mathematical equation is evaluated.

        """
        rng = random.Random(23)
        for _ in range(50):
            yaw = rng.uniform(-math.pi, math.pi)
            pitch = rng.uniform(-1.5, 1.5)
            roll = rng.uniform(-math.pi, math.pi)
            q = Quaternion.from_euler_zyx(yaw, pitch, roll)
            expected = matmul(
                matmul(rot_matrix(2, yaw), rot_matrix(1, pitch)), rot_matrix(0, roll)
            )
            self.assertLess(mat_close(q.to_matrix(), expected), 1e-12)
            got = q.to_euler_zyx()
            for a, b in zip(got, (yaw, pitch, roll), strict=True):
                self.assertAlmostEqual(a, b, delta=1e-9)

    def test_gimbal_lock_refused(self) -> None:
        """Pitch of +-pi/2 is refused; just away from it round-trips.

        References:
            [EQ-MEAS-TIME-014]. No mathematical equation is evaluated.

        """
        for pitch in (math.pi / 2, -math.pi / 2):
            q = Quaternion.from_euler_zyx(0.3, pitch, -0.2)
            with self.assertRaisesRegex(ValueError, "gimbal lock"):
                q.to_euler_zyx()
        near = Quaternion.from_euler_zyx(0.3, math.pi / 2 - 1e-4, -0.2)
        yaw, pitch, roll = near.to_euler_zyx()
        self.assertAlmostEqual(pitch, math.pi / 2 - 1e-4, delta=1e-9)
        self.assertAlmostEqual(yaw, 0.3, delta=1e-6)
        self.assertAlmostEqual(roll, -0.2, delta=1e-6)
        with self.assertRaises(ValueError):
            near.to_euler_zyx(gimbal_tolerance=1e-2)


class FrameGraphTests(unittest.TestCase):
    """Composition along a path and loop closure [EQ-MEAS-TIME-015]."""

    @staticmethod
    def graph() -> FrameGraph:
        """Return a graph body -> imu -> nav with two links.

        Returns:
            The graph.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        g = FrameGraph()
        g.add(
            Quaternion.from_euler_zyx(0.4, 0.1, -0.2).to_frame_rotation("body", "imu")
        )
        g.add(Quaternion.from_euler_zyx(-0.7, 0.3, 0.5).to_frame_rotation("imu", "nav"))
        return g

    def test_composition_order_and_inverse(self) -> None:
        """R(nav<-body) = R(nav<-imu) R(imu<-body); the reverse path is R^T.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        g = self.graph()
        r_bi = Quaternion.from_euler_zyx(0.4, 0.1, -0.2).to_matrix()
        r_in = Quaternion.from_euler_zyx(-0.7, 0.3, 0.5).to_matrix()
        full = g.transform("body", "nav")
        self.assertEqual((full.source, full.target), ("body", "nav"))
        self.assertLess(mat_close(full.matrix, matmul(r_in, r_bi)), 1e-12)
        back = g.transform("nav", "body")
        self.assertLess(mat_close(back.matrix, transpose(full.matrix)), 1e-12)
        self.assertEqual(g.frames(), ("body", "imu", "nav"))
        vec = FramedVector((1.0, 2.0, 3.0), "body", "m")
        out = full.apply(vec)
        self.assertEqual(out.frame, "nav")

    def test_loops_must_close(self) -> None:
        """A consistent third link is accepted and stores nothing; others fail.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        g = self.graph()
        good = g.transform("body", "nav")
        self.assertFalse(g.add(FrameRotation("body", "nav", good.matrix)))
        bad = Quaternion.from_euler_zyx(0.0, 0.0, 0.01).to_frame_rotation("body", "nav")
        with self.assertRaisesRegex(ValueError, "does not close"):
            g.add(bad)
        with self.assertRaisesRegex(ValueError, "does not close"):
            g.add(Quaternion.from_euler_zyx(0.1, 0, 0).to_frame_rotation("imu", "body"))
        # a new frame attached by one link is a tree edge, not a loop
        self.assertTrue(
            g.add(Quaternion.from_euler_zyx(0.1, 0, 0).to_frame_rotation("nav", "map"))
        )
        self.assertEqual(g.transform("body", "map").target, "map")

    def test_missing_links_and_unknown_frames(self) -> None:
        """Disconnected, unknown and identical frames are errors.

        References:
            [EQ-MEAS-TIME-015]. No mathematical equation is evaluated.

        """
        g = self.graph()
        g.add(Quaternion.from_euler_zyx(0.2, 0, 0).to_frame_rotation("cam", "rig"))
        with self.assertRaisesRegex(ValueError, "no chain"):
            g.transform("body", "cam")
        with self.assertRaisesRegex(ValueError, "unknown frame"):
            g.transform("body", "moon")
        with self.assertRaises(ValueError):
            g.transform("body", "body")
        with self.assertRaises(ValueError):
            FrameGraph(tolerance=0.0)
        # joining the two components later is a tree edge and works
        g.add(Quaternion.from_euler_zyx(0.0, 0.2, 0).to_frame_rotation("nav", "rig"))
        self.assertEqual(g.transform("body", "cam").target, "cam")


class AttitudeUncertainty(unittest.TestCase):
    """First-order covariance of a rotated vector [EQ-MEAS-TIME-016]."""

    def test_closed_form_on_the_first_axis(self) -> None:
        """For q = 1 and x = e1 the target-frame covariance is diag(0, c, b).

        References:
            [EQ-MEAS-TIME-016]. No mathematical equation is evaluated.

        """
        s_theta = ((0.04, 0.0, 0.0), (0.0, 0.09, 0.0), (0.0, 0.0, 0.16))
        out = rotate_with_attitude_uncertainty(
            Quaternion(1.0, 0.0, 0.0, 0.0),
            FramedVector((1.0, 0.0, 0.0), "a", "m"),
            s_theta,
            "b",
        )
        self.assertEqual(out.frame, "b")
        expected = ((0.0, 0.0, 0.0), (0.0, 0.16, 0.0), (0.0, 0.0, 0.09))
        assert out.covariance is not None
        self.assertLess(mat_close(out.covariance, expected), 1e-15)
        self.assertEqual(out.values, (1.0, 0.0, 0.0))

    def test_source_and_target_conventions_agree(self) -> None:
        """S_target = R S_source R^T gives the same covariance either way.

        References:
            [EQ-MEAS-TIME-016]. No mathematical equation is evaluated.

        """
        q = Quaternion.from_euler_zyx(0.5, -0.3, 0.8)
        r = q.to_matrix()
        s_src = ((0.04, 0.01, 0.0), (0.01, 0.09, -0.02), (0.0, -0.02, 0.16))
        s_tgt = matmul(matmul(r, s_src), transpose(r))
        x = FramedVector(
            (1.0, -2.0, 0.5),
            "a",
            "m",
            ((0.3, 0.0, 0.0), (0.0, 0.2, 0.0), (0.0, 0.0, 0.1)),
        )
        by_source = rotate_with_attitude_uncertainty(
            q, x, s_src, "b", error_in="source"
        )
        by_target = rotate_with_attitude_uncertainty(
            q, x, s_tgt, "b", error_in="target"
        )
        assert by_source.covariance is not None and by_target.covariance is not None
        self.assertLess(mat_close(by_source.covariance, by_target.covariance), 1e-12)
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty(q, x, s_src, "b", error_in="body")
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty(
                q, FramedVector((1.0, 2.0), "a"), s_src, "b"
            )
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty(
                q, x, ((1.0, 0.5, 0), (0.0, 1, 0), (0, 0, 1)), "b"
            )
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty(
                q, x, ((-1.0, 0, 0), (0, 1, 0), (0, 0, 1)), "b"
            )
        with self.assertRaises(ValueError):
            rotate_with_attitude_uncertainty(q, x, ((1.0, 0), (0, 1)), "b")

    def test_monte_carlo_within_mcse(self) -> None:
        """Seeded simulation of exp([theta]x) R x against the first-order matrix.

        Each covariance entry of the sample differs from the first-order value
        by less than four standard errors; the standard error of a sample
        covariance of near-Gaussian data is
        ``sqrt((S_ii S_jj + S_ij^2) / N)`` (Isserlis). Independent route:
        the simulation rotates with the exact quaternion of the sampled
        rotation vector, not with the linearisation.

        References:
            [EQ-MEAS-TIME-016]. No mathematical equation is evaluated.

        """
        q = Quaternion.from_euler_zyx(0.5, -0.3, 0.8)
        x = (1.0, -2.0, 0.5)
        s_theta = ((4e-4, 1e-4, 0.0), (1e-4, 9e-4, -2e-4), (0.0, -2e-4, 1.6e-3))
        for error_in in ("target", "source"):
            out = rotate_with_attitude_uncertainty(
                q, FramedVector(x, "a", "m"), s_theta, "b", error_in=error_in
            )
            assert out.covariance is not None
            chol = cholesky(s_theta)
            rng = random.Random(1620 if error_in == "target" else 1621)
            n = 20000
            samples = []
            for _ in range(n):
                z = [rng.gauss(0.0, 1.0) for _ in range(3)]
                theta = tuple(
                    sum(chol[i][k] * z[k] for k in range(3)) for i in range(3)
                )
                dq = Quaternion.from_rotation_vector(theta)
                true = dq * q if error_in == "target" else q * dq
                samples.append(true.rotate(x))
            mean = [sum(s[i] for s in samples) / n for i in range(3)]
            for i in range(3):
                for j in range(i + 1):
                    sample = sum(
                        (s[i] - mean[i]) * (s[j] - mean[j]) for s in samples
                    ) / (n - 1)
                    pred = out.covariance[i][j]
                    se = math.sqrt(
                        (out.covariance[i][i] * out.covariance[j][j] + pred**2) / n
                    )
                    self.assertLess(
                        abs(sample - pred), 4.0 * se, msg=f"{error_in} {i}{j}"
                    )


class FractionRounding(unittest.TestCase):
    """A fraction that rounds up to a whole second keeps the second it belongs to."""

    def test_fraction_near_one_is_held_below_the_next_second(self) -> None:
        """0.9999996 s is written .999999, not .000000."""
        cal = UtcCalendar(date(2016, 12, 31), 23, 59, 60, 0.9999996)
        self.assertEqual(cal.isoformat(), "2016-12-31T23:59:60.999999Z")
        cal = UtcCalendar(date(2020, 1, 1), 1, 2, 3, 0.9999999999)
        self.assertEqual(cal.isoformat(), "2020-01-01T01:02:03.999999Z")

    def test_fraction_is_rounded_to_the_nearest_microsecond(self) -> None:
        """Six digits, rounded to the nearest microsecond."""
        cal = UtcCalendar(date(2020, 1, 1), 1, 2, 3, 0.1234565)
        text = cal.isoformat()
        self.assertTrue(text.startswith("2020-01-01T01:02:03.12345"))
        self.assertEqual(len(text), len("2020-01-01T01:02:03.123456Z"))
        cal = UtcCalendar(date(2020, 1, 1), 1, 2, 3, 0.25)
        self.assertEqual(cal.isoformat(), "2020-01-01T01:02:03.250000Z")

    def test_round_trip_of_six_digit_fractions(self) -> None:
        """Parsing and writing six-digit fractions returns the text."""
        rng = random.Random(20261203)
        for _ in range(500):
            micro = rng.randrange(1, 1000000)
            text = f"2016-12-31T23:59:60.{micro:06d}Z"
            self.assertEqual(parse_iso8601_utc(text).isoformat(), text)


if __name__ == "__main__":
    unittest.main()
