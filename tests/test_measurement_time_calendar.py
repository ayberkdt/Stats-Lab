"""Tests for week dates, the basic format and time stamps with a UTC offset.

The roadmap fixtures contain no entry for these functions, so no fixture ID is
cited. The oracle is the standard library: ``date.isocalendar`` and
``date.fromisocalendar`` over every day of 1900 to 2100, ``datetime`` with a
fixed-offset ``timezone`` for the shift of the offset, and ``strftime`` for
the basic layout. Leap-second behaviour is checked against the printed IANA
rows (``IANA_LEAP_SECOND_ROWS``) by consecutive TAI seconds. Everything is
exact (integers and strings), so there is no tolerance.

References:
    [EQ-MEAS-TIME-040], [EQ-MEAS-TIME-041], [EQ-MEAS-TIME-042],
    [EQ-MEAS-TIME-012].

"""

from __future__ import annotations

import calendar
import random
import unittest
from datetime import UTC, date, datetime, timedelta, timezone

from uncertis.foundations.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    IANA_LEAP_SECOND_ROWS,
    IANA_LEAP_SECOND_TABLE,
    NTP_EPOCH,
    OffsetReading,
    UtcCalendar,
    date_from_week,
    format_iso8601_date,
    iso_week_date,
    ntp_to_date,
    offset_text_to_tai,
    parse_iso8601,
    parse_iso8601_date,
    tai_to_offset_text,
    utc_calendar_to_tai,
    weeks_in_iso_year,
)

FIRST = date(1900, 1, 1)
LAST = date(2100, 12, 31)


def every_day() -> list[date]:
    """Return every date from 1900-01-01 to 2100-12-31.

    References:
        [EQ-MEAS-TIME-040]. No mathematical equation is evaluated.

    """
    count = (LAST - FIRST).days + 1
    return [FIRST + timedelta(days=i) for i in range(count)]


class WeekDateTests(unittest.TestCase):
    """Week dates against ``isocalendar`` over every day of 1900 to 2100."""

    def test_week_date_every_day_1900_2100(self) -> None:
        """Week-numbering year, week and weekday equal ``isocalendar``."""
        days = every_day()
        self.assertEqual(len(days), 73414)
        for day in days:
            iso = day.isocalendar()
            wd = iso_week_date(day)
            self.assertEqual((wd.year, wd.week, wd.weekday), (iso[0], iso[1], iso[2]))

    def test_inverse_every_day_1900_2100(self) -> None:
        """``date_from_week`` inverts the week date and equals ``fromisocalendar``."""
        for day in every_day():
            y, w, d = day.isocalendar()
            self.assertEqual(date_from_week(y, w, d), day)
            self.assertEqual(date_from_week(y, w, d), date.fromisocalendar(y, w, d))

    def test_every_text_layout_every_day_1900_2100(self) -> None:
        """Four layouts are written as the stdlib writes them and read back."""
        for day in every_day():
            y, w, d = day.isocalendar()
            extended = day.isoformat()
            basic = day.strftime("%Y%m%d")
            week_ext = f"{y:04d}-W{w:02d}-{d}"
            week_basic = f"{y:04d}W{w:02d}{d}"
            self.assertEqual(format_iso8601_date(day), extended)
            self.assertEqual(format_iso8601_date(day, basic=True), basic)
            self.assertEqual(format_iso8601_date(day, week=True), week_ext)
            self.assertEqual(
                format_iso8601_date(day, basic=True, week=True), week_basic
            )
            for text in (extended, basic, week_ext, week_basic):
                self.assertEqual(parse_iso8601_date(text), day)

    def test_weeks_in_year_1900_2100(self) -> None:
        """52 or 53 weeks equals the largest week seen in that year."""
        largest: dict[int, int] = {}
        for day in every_day():
            y, w, _ = day.isocalendar()
            largest[y] = max(largest.get(y, 0), w)
        for year in range(1901, 2101):
            self.assertEqual(weeks_in_iso_year(year), largest[year], msg=str(year))
        long_years = [y for y in range(1901, 2101) if largest[y] == 53]
        # independent route: a year has 53 weeks when 1 January is a Thursday,
        # or a Wednesday in a leap year (classical rule, counted here)
        by_rule = [
            y
            for y in range(1901, 2101)
            if date(y, 1, 1).weekday() == 3
            or (calendar.isleap(y) and date(y, 1, 1).weekday() == 2)
        ]
        self.assertEqual(long_years, by_rule)

    def test_nonexistent_weeks_refused(self) -> None:
        """Week 53 of a 52-week year, weekday 0 or 8, week 0 are refused."""
        self.assertEqual(weeks_in_iso_year(2021), 52)
        for text in (
            "2021-W53-1",
            "2021W531",
            "2021-W00-1",
            "2021-W01-0",
            "2021-W01-8",
        ):
            with self.assertRaises(ValueError, msg=text):
                parse_iso8601_date(text)
        self.assertEqual(parse_iso8601_date("2020-W53-7"), date(2021, 1, 3))
        with self.assertRaises(ValueError):
            date_from_week(2021, 53, 1)

    def test_known_boundaries(self) -> None:
        """2021-01-03 is 2020-W53-7 and 2018-12-31 is 2019-W01-1 (isocalendar)."""
        self.assertEqual(format_iso8601_date(date(2021, 1, 3), week=True), "2020-W53-7")
        self.assertEqual(date(2021, 1, 3).isocalendar()[:3], (2020, 53, 7))
        self.assertEqual(
            format_iso8601_date(date(2018, 12, 31), basic=True, week=True), "2019W011"
        )

    def test_malformed_dates_refused(self) -> None:
        """Mixed, reduced and impossible dates are refused with ValueError."""
        for text in (
            "2024-0229",
            "202402-29",
            "2023-02-29",
            "20230229",
            "2024-W1-1",
            "2024W01",
            "2024-001",
            "24-01-01",
            "",
        ):
            with self.assertRaises(ValueError, msg=text):
                parse_iso8601_date(text)


class OffsetStampTests(unittest.TestCase):
    """Offsets, layouts and the shift of the clock against ``datetime``."""

    OFFSETS = (0, 330, -210, 840, -720, 345, 60, -60, 1439, -1439)

    def test_offsets_against_datetime_timezone(self) -> None:
        """20000 seeded instants: UTC fields equal ``astimezone`` of the stdlib."""
        rng = random.Random(20261203)
        start = datetime(1972, 1, 1)
        span = int((datetime(2027, 6, 27) - start).total_seconds())
        for _ in range(20000):
            utc_dt = start + timedelta(seconds=rng.randrange(span))
            off = rng.choice(self.OFFSETS)
            zone = timezone(timedelta(minutes=off))
            local = utc_dt.replace(tzinfo=UTC).astimezone(zone)
            hours, minutes = divmod(abs(off), 60)
            sign = "+" if off >= 0 else "-"
            ext_zone = "Z" if off == 0 else f"{sign}{hours:02d}:{minutes:02d}"
            basic_zone = "Z" if off == 0 else f"{sign}{hours:02d}{minutes:02d}"
            y, w, d = local.isocalendar()
            texts = {
                local.strftime("%Y-%m-%dT%H:%M:%S") + ext_zone: (False, False),
                local.strftime("%Y%m%dT%H%M%S") + basic_zone: (True, False),
                f"{y:04d}-W{w:02d}-{d}" + local.strftime("T%H:%M:%S") + ext_zone: (
                    False,
                    True,
                ),
                f"{y:04d}W{w:02d}{d}" + local.strftime("T%H%M%S") + basic_zone: (
                    True,
                    True,
                ),
            }
            for text, (basic, week) in texts.items():
                reading = parse_iso8601(text)
                utc = reading.to_utc()
                self.assertEqual(
                    (utc.day, utc.hour, utc.minute, utc.second),
                    (utc_dt.date(), utc_dt.hour, utc_dt.minute, utc_dt.second),
                    msg=text,
                )
                self.assertEqual(reading.offset_minutes, off)
                self.assertEqual(reading.isoformat(basic=basic, week=week), text)
                again = OffsetReading.from_utc(utc, off)
                self.assertEqual(again, reading)

    def test_tai_round_trip_in_every_layout(self) -> None:
        """Text -> TAI -> text is the identity for the four layouts and offsets."""
        rng = random.Random(7)
        start = datetime(1972, 1, 1)
        span = int((datetime(2027, 6, 27) - start).total_seconds())
        for _ in range(2000):
            utc_dt = start + timedelta(seconds=rng.randrange(span))
            off = rng.choice(self.OFFSETS)
            cal = UtcCalendar(utc_dt.date(), utc_dt.hour, utc_dt.minute, utc_dt.second)
            stamp = utc_calendar_to_tai(cal)
            for basic in (False, True):
                for week in (False, True):
                    text = tai_to_offset_text(stamp, off, basic=basic, week=week)
                    self.assertEqual(offset_text_to_tai(text), stamp, msg=text)
            ntp = (utc_dt - datetime(1900, 1, 1)).days * 86400 + (
                utc_dt - datetime(1900, 1, 1)
            ).seconds
            self.assertEqual(
                stamp.seconds,
                ntp + IANA_LEAP_SECOND_TABLE.utc_to_tai_offset(float(ntp)),
            )
            self.assertEqual(stamp.epoch, NTP_EPOCH)

    def test_same_instant_in_three_zones_is_one_tai_stamp(self) -> None:
        """One instant written in three zones converts to one TAI stamp."""
        texts = (
            "2020-03-01T12:00:00Z",
            "2020-03-01T17:30:00+05:30",
            "20200301T083000-0330",
            "2020-W09-7T12:00:00+00:00",
            "2020W097T130000+01",
        )
        stamps = {offset_text_to_tai(t) for t in texts}
        self.assertEqual(len(stamps), 1)

    def test_fraction_is_kept(self) -> None:
        """A fraction of a second survives the shift and is written to 6 digits."""
        reading = parse_iso8601("2021-05-06T07:08:09.25+02:00")
        self.assertEqual(reading.fraction, 0.25)
        self.assertEqual(reading.to_utc().isoformat(), "2021-05-06T05:08:09.250000Z")
        self.assertEqual(reading.isoformat(), "2021-05-06T07:08:09.250000+02:00")
        late = OffsetReading(date(2021, 1, 1), 0, 0, 0, 0.9999996)
        self.assertEqual(late.isoformat(), "2021-01-01T00:00:00.999999Z")

    def test_refusals(self) -> None:
        """Layouts outside the documented restriction raise ValueError."""
        for text in (
            "2021-05-06T07:08:09",
            "2021-05-06 07:08:09Z",
            "2021-05-06T07:08:09+0200",
            "20210506T070809+02:00",
            "20210506T07:08:09Z",
            "2021-05-06T070809Z",
            "2021-05-06T07:08:09-00:00",
            "2021-05-06T24:00:00Z",
            "2021-05-06T07:60:00Z",
            "2021-05-06T07:08:61Z",
            "2021-05-06T07:08:09+24:00",
            "2021-05-06T07:08:09+05:60",
            "2021-05-06T07:08Z",
            "2021-05-06",
        ):
            with self.assertRaises(ValueError, msg=text):
                parse_iso8601(text).to_utc()
        with self.assertRaises(ValueError):
            OffsetReading(date(2021, 1, 1), 0, 0, 0, 0.0, 1440)

    def test_edge_of_supported_years(self) -> None:
        """A shift that leaves the years 1 to 9999 raises ValueError."""
        with self.assertRaises(ValueError):
            parse_iso8601("0001-01-01T00:00:00+01:00").to_utc()
        self.assertEqual(date_from_week(9999, 52, 5), date(9999, 12, 31))
        with self.assertRaises(ValueError):
            date_from_week(9999, 52, 7)  # would be 10000-01-02
        self.assertEqual(iso_week_date(date(9999, 12, 31)).week, 52)


class LeapSecondWithOffsetTests(unittest.TestCase):
    """The second 60 seen from another zone, on the 27 leap-second days."""

    LEAP_DAYS = [
        ntp_to_date(ntp) - timedelta(days=1)
        for (ntp, _d, _text), (_n0, _d0, _t0) in zip(
            IANA_LEAP_SECOND_ROWS[1:], IANA_LEAP_SECOND_ROWS[:-1], strict=True
        )
    ]

    def test_27_leap_days_and_the_printed_steps(self) -> None:
        """Every step of the printed list is +1 s, 27 days in all."""
        self.assertEqual(len(self.LEAP_DAYS), 27)
        steps = [
            b[1] - a[1]
            for a, b in zip(
                IANA_LEAP_SECOND_ROWS[:-1], IANA_LEAP_SECOND_ROWS[1:], strict=True
            )
        ]
        self.assertEqual(set(steps), {1})
        self.assertEqual(self.LEAP_DAYS[0], date(1972, 6, 30))
        self.assertEqual(self.LEAP_DAYS[-1], date(2016, 12, 31))

    def test_second_60_in_other_zones_every_leap_day(self) -> None:
        """23:59:60 UTC is one TAI second after 23:59:59 and before midnight."""
        for day in self.LEAP_DAYS:
            utc_text = f"{day.isoformat()}T23:59:60Z"
            tai = offset_text_to_tai(utc_text)
            before = offset_text_to_tai(f"{day.isoformat()}T23:59:59Z")
            after = offset_text_to_tai(
                f"{(day + timedelta(days=1)).isoformat()}T00:00:00Z"
            )
            self.assertEqual(tai.seconds - before.seconds, 1.0, msg=utc_text)
            self.assertEqual(after.seconds - tai.seconds, 1.0, msg=utc_text)
            for off, sign in ((330, "+"), (-300, "-"), (-210, "-"), (840, "+")):
                local = OffsetReading.from_utc(UtcCalendar(day, 23, 59, 60), off)
                self.assertEqual(local.second, 60)
                text = local.isoformat()
                self.assertTrue(
                    text.endswith(f"{sign}{abs(off) // 60:02d}:{abs(off) % 60:02d}")
                )
                self.assertEqual(offset_text_to_tai(text), tai, msg=text)
                self.assertEqual(tai_to_offset_text(tai, off), text)
                basic = local.isoformat(basic=True, week=True)
                self.assertEqual(offset_text_to_tai(basic), tai, msg=basic)

    def test_end_of_2016_seen_from_india(self) -> None:
        """2016-12-31T23:59:60Z is 2017-01-01T05:29:60+05:30 (week 2016-W52-7)."""
        text = tai_to_offset_text(offset_text_to_tai("2016-12-31T23:59:60Z"), 330)
        self.assertEqual(text, "2017-01-01T05:29:60+05:30")
        local = parse_iso8601(text)
        self.assertEqual(local.to_utc().isoformat(), "2016-12-31T23:59:60Z")
        self.assertEqual(local.isoformat(basic=True, week=True), "2016W527T052960+0530")

    def test_second_60_refused_elsewhere(self) -> None:
        """A local second 60 that is not 23:59:60 UTC on a leap day is refused."""
        for text in (
            "2017-01-01T05:30:60+05:30",
            "2016-12-31T23:59:60+01:00",
            "2015-12-31T23:59:60Z",
            "2017-01-01T05:29:60+05:00",
        ):
            with self.assertRaises(ValueError, msg=text):
                offset_text_to_tai(text)
        with self.assertRaises(ValueError):
            parse_iso8601("2016-12-31T23:59:60Z").to_utc(None)

    def test_negative_leap_second_table_in_a_zone(self) -> None:
        """A synthetic negative leap second refuses 23:59:59 UTC from any zone."""
        from uncertis.measurement import LeapSecondTable

        midnight = float((date(2030, 1, 1) - date(1900, 1, 1)).days * 86400)
        table = LeapSecondTable(
            NTP_EPOCH, ((0.0, 10.0), (midnight, 9.0)), midnight + 10.0, True
        )
        with self.assertRaises(ValueError):
            parse_iso8601("2029-12-31T23:59:59Z").to_utc(table)
        with self.assertRaises(ValueError):
            parse_iso8601("2030-01-01T05:29:59+05:30").to_utc(table)
        ok = parse_iso8601("2029-12-31T23:59:58Z").to_utc(table)
        self.assertEqual((ok.hour, ok.minute, ok.second), (23, 59, 58))

    def test_relative_scale_stamp_is_refused_for_conversion(self) -> None:
        """A non-TAI stamp cannot be written as a calendar reading."""
        with self.assertRaises(ValueError):
            tai_to_offset_text(TimeStamp(1.0, TimeScale.RELATIVE, NTP_EPOCH), 0)


if __name__ == "__main__":
    unittest.main()
