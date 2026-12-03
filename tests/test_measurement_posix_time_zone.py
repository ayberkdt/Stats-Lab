"""Tests for daylight-saving rules read from POSIX time-zone strings.

The roadmap fixtures (``docs/research/measurement-roadmap/data/fixtures.json``)
contain no entry for these functions, so no ``FX-`` identifier is used. The
string grammar and the date forms are classical rules that were not read, so
every behaviour is checked against an independent route:

- ``datetime.date`` and ``calendar`` for the day arithmetic and a day-by-day
  walk of each rule date form (``Mm.w.d``, ``Jn`` and ``n``) for every
  parameter combination and year;
- a reference evaluation written here from the rule table with ``datetime``
  arithmetic and intervals of daylight time (not the merged-event logic of the
  library), compared at every hour of a range and at the second of each
  transition;
- the standard library ``zoneinfo`` for zones whose current rule equals a
  string, at every hour from the year the rule began to 2030 (the zones and
  years are listed in ``ZONES``), including the folds of ambiguous and
  nonexistent local times (PEP 495). The comparison is skipped, with the
  reason, when ``zoneinfo`` has no data for the zone;
- transition instants worked out by hand for 2024.

References:
    [EQ-MEAS-TIME-073], [EQ-MEAS-TIME-074], [EQ-MEAS-TIME-075].

"""

from __future__ import annotations

import calendar
import functools
import random
import unittest
from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from probstat.measurement import (
    PosixTimeZone,
    TransitionRule,
    civil_from_unix_seconds,
    days_from_civil,
    local_to_utc,
    parse_posix_tz,
    unix_seconds_from_civil,
)

EPOCH_ORDINAL = date(1970, 1, 1).toordinal()
EPOCH = datetime(1970, 1, 1)

# name, TZ string, first year in which the rule holds in the tz database.
ZONES = (
    ("Europe/Berlin", "CET-1CEST,M3.5.0,M10.5.0/3", 2000),
    ("Europe/Dublin", "IST-1GMT0,M10.5.0,M3.5.0/1", 2000),
    ("Europe/London", "GMT0BST,M3.5.0/1,M10.5.0", 2000),
    ("Europe/Athens", "EET-2EEST,M3.5.0/3,M10.5.0/4", 2000),
    ("America/New_York", "EST5EDT,M3.2.0,M11.1.0", 2007),
    ("Australia/Sydney", "AEST-10AEDT,M10.1.0,M4.1.0/3", 2008),
    ("Pacific/Auckland", "NZST-12NZDT,M9.5.0,M4.1.0/3", 2008),
    ("America/Nuuk", "<-02>2<-01>,M3.5.0/-1,M10.5.0/0", 2024),
    ("Asia/Kolkata", "IST-5:30", 2000),
    ("Asia/Tokyo", "JST-9", 2000),
)
LAST_YEAR = 2030


def utc_dt(seconds: int) -> datetime:
    """Return the aware UTC datetime of POSIX seconds.

    Args:
        seconds: POSIX seconds.

    Returns:
        The datetime.

    References:
        [EQ-MEAS-TIME-074]. No mathematical equation is evaluated.

    """
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(seconds=seconds)


# Reference rule table: name, east offsets, ((form, args, seconds) start and end).
REFERENCE = {
    "EST5EDT,M3.2.0,M11.1.0": (
        -18000,
        -14400,
        ("M", (3, 2, 0), 7200),
        ("M", (11, 1, 0), 7200),
    ),
    "AEST-10AEDT,M10.1.0,M4.1.0/3": (
        36000,
        39600,
        ("M", (10, 1, 0), 7200),
        ("M", (4, 1, 0), 10800),
    ),
    "<-02>2<-01>,M3.5.0/-1,M10.5.0/0": (
        -7200,
        -3600,
        ("M", (3, 5, 0), -3600),
        ("M", (10, 5, 0), 0),
    ),
    "IST-1GMT0,M10.5.0,M3.5.0/1": (
        3600,
        0,
        ("M", (10, 5, 0), 7200),
        ("M", (3, 5, 0), 3600),
    ),
    "XST3XDT2:30,J60/0,J300/26": (-10800, -9000, ("J", (60,), 0), ("J", (300,), 93600)),
    "YST-2YDT,59/1,300/-3": (7200, 10800, ("N", (59,), 3600), ("N", (300,), -10800)),
    "ZST0ZDT-1:15:30,M4.1.1/-24,M10.5.0/50": (
        0,
        4530,
        ("M", (4, 1, 1), -86400),
        ("M", (10, 5, 0), 180000),
    ),
    "NZST-12NZDT,M9.5.0,M4.1.0/3": (
        43200,
        46800,
        ("M", (9, 5, 0), 7200),
        ("M", (4, 1, 0), 10800),
    ),
}


def ref_rule_date(form: str, args: tuple[int, ...], year: int) -> date:
    """Return the date of a rule by walking the days of the calendar.

    Args:
        form: ``"M"``, ``"J"`` or ``"N"``.
        args: ``(month, week, weekday)``, ``(n,)`` or ``(n,)``.
        year: The year.

    Returns:
        The date.

    References:
        [EQ-MEAS-TIME-073].

    """
    if form == "M":
        month, week, weekday = args
        days = [
            date(year, month, d)
            for d in range(1, calendar.monthrange(year, month)[1] + 1)
        ]
        matching = [d for d in days if (d.weekday() + 1) % 7 == weekday]
        return matching[week - 1] if week <= len(matching) else matching[-1]
    if form == "J":
        walk = []
        day = date(year, 1, 1)
        while day.year == year:
            if not (day.month == 2 and day.day == 29):
                walk.append(day)
            day += timedelta(days=1)
        return walk[args[0] - 1]
    return date(year, 1, 1) + timedelta(days=args[0])


@functools.cache
def ref_instants(key: str, year: int) -> tuple[int, int]:
    """Return the UTC instants of the start and the end of a rule in a year.

    Args:
        key: A key of ``REFERENCE``.
        year: The year of the rule dates.

    Returns:
        ``(start, end)`` in POSIX seconds, from datetime arithmetic.

    References:
        [EQ-MEAS-TIME-074].

    """
    std, dst, start, end = REFERENCE[key]
    out = []
    for (form, args, secs), off in ((start, std), (end, dst)):
        day = ref_rule_date(form, args, year)
        naive = datetime(day.year, day.month, day.day) + timedelta(seconds=secs - off)
        out.append(int((naive - EPOCH).total_seconds()))
    return out[0], out[1]


def ref_offset(key: str, instant: int) -> int:
    """Return the offset in force from intervals of daylight time.

    A season starts at the start instant of a year and ends at the first end
    instant after it.

    Args:
        key: A key of ``REFERENCE``.
        instant: POSIX seconds.

    Returns:
        The offset in seconds east of UTC.

    References:
        [EQ-MEAS-TIME-074].

    """
    std, dst, _, _ = REFERENCE[key]
    year = utc_dt(instant).year
    for yr in (year - 1, year, year + 1):
        begin, finish = ref_instants(key, yr)
        if finish <= begin:
            finish = ref_instants(key, yr + 1)[1]
        if begin <= instant < finish:
            return dst
    return std


class TestCivilArithmetic(unittest.TestCase):
    """Day numbers and civil fields against ``datetime``."""

    def test_every_day_of_1900_to_2100(self) -> None:
        """The day number equals the ordinal difference and reads back."""
        day = date(1900, 1, 1)
        while day.year <= 2100:
            number = day.toordinal() - EPOCH_ORDINAL
            self.assertEqual(days_from_civil(day.year, day.month, day.day), number)
            day += timedelta(days=1)

    def test_seeded_years_and_instants(self) -> None:
        """Years 1 to 9999 and seeded instants against ``datetime``."""
        rng = random.Random(7)
        for _ in range(3000):
            y, m = rng.randint(1, 9999), rng.randint(1, 12)
            d = rng.randint(1, calendar.monthrange(y, m)[1])
            self.assertEqual(
                days_from_civil(y, m, d), date(y, m, d).toordinal() - EPOCH_ORDINAL
            )
        for _ in range(5000):
            sec = rng.randint(-2_000_000_000, 6_000_000_000)
            civil = civil_from_unix_seconds(sec)
            ref = utc_dt(sec)
            self.assertEqual(
                civil, (ref.year, ref.month, ref.day, ref.hour, ref.minute, ref.second)
            )
            self.assertEqual(unix_seconds_from_civil(*civil), sec)
        with self.assertRaises(ValueError):
            days_from_civil(2023, 2, 29)
        with self.assertRaises(ValueError):
            unix_seconds_from_civil(2023, 1, 1, 24)
        with self.assertRaises(ValueError):
            unix_seconds_from_civil(2016, 12, 31, 23, 59, 60)


class TestRuleDates(unittest.TestCase):
    """The three date forms against a day-by-day walk."""

    def test_month_week_weekday_all_combinations(self) -> None:
        """All 420 ``Mm.w.d`` rules in 1990 to 2030 (week 5 is the last)."""
        for year in range(1990, 2031):
            for month in range(1, 13):
                for week in range(1, 6):
                    for weekday in range(7):
                        rule = TransitionRule("M", month, week, weekday)
                        ref = ref_rule_date("M", (month, week, weekday), year)
                        self.assertEqual(
                            rule.day_number(year), ref.toordinal() - EPOCH_ORDINAL
                        )

    def test_julian_and_zero_based_days(self) -> None:
        """``Jn`` skips 29 February and ``n`` counts it, in common and leap years."""
        for year in (1900, 1999, 2000, 2001, 2023, 2024, 2100):
            for n in range(1, 366):
                ref = ref_rule_date("J", (n,), year)
                got = TransitionRule("J", day=n).day_number(year)
                self.assertEqual(got, ref.toordinal() - EPOCH_ORDINAL)
            for n in range(0, 366):
                ref = ref_rule_date("N", (n,), year)
                got = TransitionRule("N", day=n).day_number(year)
                self.assertEqual(got, ref.toordinal() - EPOCH_ORDINAL)
        # J60 is 1 March in every year, n = 59 is 29 February in a leap year.
        self.assertEqual(
            TransitionRule("J", day=60).day_number(2024),
            days_from_civil(2024, 3, 1),
        )
        self.assertEqual(
            TransitionRule("N", day=59).day_number(2024),
            days_from_civil(2024, 2, 29),
        )

    def test_rule_refusals(self) -> None:
        """Out-of-range fields are refused."""
        for args in (
            ("M", 0, 1, 0, 0),
            ("M", 13, 1, 0, 0),
            ("M", 3, 0, 0, 0),
            ("M", 3, 6, 0, 0),
            ("M", 3, 1, 7, 0),
            ("J", 0, 0, 0, 0),
            ("J", 0, 0, 0, 366),
            ("N", 0, 0, 0, 366),
            ("N", 0, 0, 0, -1),
            ("Q", 0, 0, 0, 0),
        ):
            with self.assertRaises(ValueError):
                TransitionRule(*args)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            TransitionRule("M", 3, 1, 0, 0, 168 * 3600)


class TestParsing(unittest.TestCase):
    """The grammar: fields, the canonical text and refusals."""

    def test_fields_of_known_strings(self) -> None:
        """Names, offsets (sign reversed) and rules."""
        us = parse_posix_tz("EST5EDT,M3.2.0,M11.1.0")
        self.assertEqual((us.std_name, us.std_offset), ("EST", -18000))
        self.assertEqual((us.dst_name, us.dst_offset), ("EDT", -14400))
        self.assertEqual(us.start, TransitionRule("M", 3, 2, 0, 0, 7200))
        self.assertEqual(us.end, TransitionRule("M", 11, 1, 0, 0, 7200))
        nuuk = parse_posix_tz("<-02>2<-01>,M3.5.0/-1,M10.5.0/0")
        self.assertEqual((nuuk.std_name, nuuk.std_offset), ("-02", -7200))
        self.assertEqual(nuuk.dst_offset, -3600)
        self.assertEqual(nuuk.start.seconds, -3600)  # type: ignore[union-attr]
        self.assertEqual(nuuk.end.seconds, 0)  # type: ignore[union-attr]
        india = parse_posix_tz("<+0530>-5:30")
        self.assertEqual((india.std_name, india.std_offset), ("+0530", 19800))
        self.assertFalse(india.has_dst)
        odd = parse_posix_tz("XST3XDT2:30,J60/0,J300/26:30:15")
        self.assertEqual(odd.dst_offset, -9000)
        self.assertEqual(
            odd.end, TransitionRule("J", day=300, seconds=26 * 3600 + 1815)
        )
        self.assertEqual(parse_posix_tz("ABC-24").std_offset, 86400)
        for key, (std, dst, _, _) in REFERENCE.items():
            zone = parse_posix_tz(key)
            self.assertEqual((zone.std_offset, zone.dst_offset), (std, dst))

    def test_text_round_trip(self) -> None:
        """Writing a parsed string and reading it back gives an equal zone."""
        texts = [key for key in REFERENCE] + [z[1] for z in ZONES]
        texts += ["<+0545>-5:45", "ABC-1ABD2,M1.1.1/1:30,M2.2.2/-1:00:01"]
        for text in texts:
            zone = parse_posix_tz(text)
            again = parse_posix_tz(zone.text())
            self.assertEqual(again, zone)
        self.assertEqual(
            parse_posix_tz("EST5EDT,M3.2.0/2,M11.1.0/2").text(),
            "EST5EDT,M3.2.0,M11.1.0",
        )

    def test_refusals(self) -> None:
        """Strings outside the supported grammar are refused."""
        bad = [
            "",
            "EST",
            "ES5",
            "EST25",
            "EST5:60",
            "EST 5",
            ":EST5",
            "EST5EDT",
            "EST5EDT,M3.2.0",
            "EST5EDT,M13.1.0,M11.1.0",
            "EST5EDT,M3.6.0,M11.1.0",
            "EST5EDT,M3.2.7,M11.1.0",
            "EST5EDT,J0,J300",
            "EST5EDT,J366,J300",
            "EST5EDT,366,300",
            "EST5EDT,M3.2.0/168,M11.1.0",
            "EST5EDT,M3.2.0,M11.1.0,M1.1.1",
            "EST5EDT,M3.2.0,M11.1.0x",
            "<ab>5",
            "<EST>5>",
        ]
        for text in bad:
            with self.assertRaises(ValueError, msg=text):
                parse_posix_tz(text)
        with self.assertRaises(ValueError):
            PosixTimeZone("EST", -18000, "EDT")
        with self.assertRaises(ValueError):
            PosixTimeZone("EST", 100000)
        with self.assertRaises(ValueError):
            PosixTimeZone("E", 0)


class TestTransitionsByHand(unittest.TestCase):
    """Transition instants of 2024 worked out by hand."""

    def instants(self, text: str, year: int) -> list[int]:
        """Return the transition instants of a year."""
        return [t.instant for t in parse_posix_tz(text).transitions(year)]

    def test_us_europe_and_australia_2024(self) -> None:
        """New York, Berlin and Sydney in 2024."""
        stamp = unix_seconds_from_civil
        self.assertEqual(
            self.instants("EST5EDT,M3.2.0,M11.1.0", 2024),
            [stamp(2024, 3, 10, 7), stamp(2024, 11, 3, 6)],
        )
        self.assertEqual(
            self.instants("CET-1CEST,M3.5.0,M10.5.0/3", 2024),
            [stamp(2024, 3, 31, 1), stamp(2024, 10, 27, 1)],
        )
        # Sydney: the end (first Sunday of April, 03:00 AEDT = 16:00 UTC on the
        # Saturday) comes before the start (first Sunday of October, 02:00 AEST).
        self.assertEqual(
            self.instants("AEST-10AEDT,M10.1.0,M4.1.0/3", 2024),
            [stamp(2024, 4, 6, 16), stamp(2024, 10, 5, 16)],
        )

    def test_us_2024_hours(self) -> None:
        """The offsets one second either side and the special local hours."""
        zone = parse_posix_tz("EST5EDT,M3.2.0,M11.1.0")
        start = unix_seconds_from_civil(2024, 3, 10, 7)
        end = unix_seconds_from_civil(2024, 11, 3, 6)
        self.assertEqual(
            (zone.utc_offset(start - 1), zone.utc_offset(start)), (-18000, -14400)
        )
        self.assertEqual(
            (zone.utc_offset(end - 1), zone.utc_offset(end)), (-14400, -18000)
        )
        self.assertEqual(zone.abbreviation(start), "EDT")
        self.assertEqual(zone.abbreviation(end), "EST")
        self.assertTrue(zone.is_dst(start))
        self.assertFalse(zone.is_dst(end))
        gap = local_to_utc(zone, 2024, 3, 10, 2, 30)
        self.assertEqual(gap.status, "nonexistent")
        self.assertEqual(gap.instants, (start + 1800, start - 1800))
        self.assertEqual(gap.offsets, (-18000, -14400))
        self.assertEqual(gap.transition.kind, "dst-start")  # type: ignore[union-attr]
        amb = local_to_utc(zone, 2024, 11, 3, 1, 30)
        self.assertEqual(amb.status, "ambiguous")
        self.assertEqual(amb.instants, (end - 1800, end + 1800))
        self.assertEqual(amb.choose(1) - amb.choose(0), 3600)
        self.assertEqual(local_to_utc(zone, 2024, 11, 3, 2, 0).status, "unique")
        self.assertEqual(local_to_utc(zone, 2024, 3, 10, 3, 0).status, "unique")
        self.assertEqual(local_to_utc(zone, 2024, 3, 10, 1, 59, 59).status, "unique")
        with self.assertRaises(ValueError):
            amb.choose(2)

    def test_hours_per_year_that_are_special(self) -> None:
        """One skipped and one repeated local hour a year in the US rule."""
        zone = parse_posix_tz("EST5EDT,M3.2.0,M11.1.0")
        counts = {"unique": 0, "ambiguous": 0, "nonexistent": 0}
        for day in range(366):
            base = days_from_civil(2024, 1, 1) + day
            for hour in range(24):
                counts[zone.resolve(base * 86400 + hour * 3600).status] += 1
        self.assertEqual(
            counts, {"unique": 366 * 24 - 2, "ambiguous": 1, "nonexistent": 1}
        )


class TestAgainstReferenceRule(unittest.TestCase):
    """The library against a day-by-day evaluation of each rule."""

    def test_offset_every_hour(self) -> None:
        """Every hour of 2004 to 2006 for each rule of the table."""
        for key in REFERENCE:
            zone = parse_posix_tz(key)
            start = unix_seconds_from_civil(2004, 1, 1)
            stop = unix_seconds_from_civil(2007, 1, 1)
            for t in range(start, stop, 3600):
                self.assertEqual(zone.utc_offset(t), ref_offset(key, t), (key, t))

    def test_offset_at_the_second_of_each_transition(self) -> None:
        """One second before and at each transition of 1999 to 2031."""
        for key in REFERENCE:
            zone = parse_posix_tz(key)
            for year in range(1999, 2032):
                for t in ref_instants(key, year):
                    for probe in (t - 1, t, t + 1):
                        self.assertEqual(
                            zone.utc_offset(probe), ref_offset(key, probe), (key, probe)
                        )
                    got = [m.instant for m in zone.transitions(year)]
                    self.assertIn(t, got)

    def test_local_resolution_round_trip(self) -> None:
        """Every hour of 2005: UTC to local and back, with the fold."""
        for key in REFERENCE:
            zone = parse_posix_tz(key)
            start = unix_seconds_from_civil(2005, 1, 1)
            stop = unix_seconds_from_civil(2006, 1, 1)
            for t in range(start, stop, 5400):
                local = zone.to_local(t)
                self.assertEqual(local.offset, ref_offset(key, t))
                res = zone.resolve(local.local_seconds)
                self.assertIn(res.status, ("unique", "ambiguous"))
                self.assertEqual(res.choose(local.fold), t, (key, t))
                self.assertEqual(res.status == "ambiguous", res.transition is not None)

    def test_special_hours_match_the_jump_of_each_transition(self) -> None:
        """The skipped or repeated local span equals the jump of the clock."""
        for key in REFERENCE:
            zone = parse_posix_tz(key)
            for year in (2004, 2005):
                for moment in zone.transitions(year):
                    self.assertEqual(
                        moment.shift, moment.offset_after - moment.offset_before
                    )
                    lo = min(moment.local_before, moment.local_after)
                    hi = max(moment.local_before, moment.local_after)
                    if moment.shift == 0:
                        continue
                    want = "nonexistent" if moment.shift > 0 else "ambiguous"
                    for local in (lo, hi - 1, (lo + hi) // 2):
                        self.assertEqual(zone.resolve(local).status, want)
                    for local in (lo - 1, hi):
                        self.assertEqual(zone.resolve(local).status, "unique")


class TestAgainstZoneinfo(unittest.TestCase):
    """The offsets and the folds against the standard library ``zoneinfo``."""

    def zone(self, name: str) -> ZoneInfo:
        """Return a zone or skip the test with the reason."""
        try:
            return ZoneInfo(name)
        except ZoneInfoNotFoundError:
            self.skipTest(f"zoneinfo has no data for {name}")
        raise AssertionError("unreachable")

    def hourly(self, name: str, text: str, first: int, step: int) -> int:
        """Compare the offset at every ``step`` seconds from ``first`` to 2030."""
        zi = self.zone(name)
        zone = parse_posix_tz(text)
        start = unix_seconds_from_civil(first, 1, 1)
        stop = unix_seconds_from_civil(LAST_YEAR + 1, 1, 1)
        count = 0
        for t in range(start, stop, step):
            ref = datetime.fromtimestamp(t, zi).utcoffset()
            assert ref is not None
            if zone.utc_offset(t) != int(ref.total_seconds()):
                self.fail(f"{name}: offset differs at {civil_from_unix_seconds(t)}")
            count += 1
        return count

    def test_offsets_every_hour(self) -> None:
        """Every hour from the first year of the rule to 2030.

        The two zones without daylight time are read every sixth hour.
        """
        total = 0
        for name, text, first in ZONES:
            step = 6 * 3600 if "," not in text else 3600
            total += self.hourly(name, text, first, step)
        self.assertGreater(total, 600000)

    def test_folds_of_local_readings(self) -> None:
        """Ambiguous, nonexistent and unique local readings with their instants."""
        checked = {"unique": 0, "ambiguous": 0, "nonexistent": 0}
        for name, text, first in ZONES:
            if "," not in text:
                continue
            zi = self.zone(name)
            zone = parse_posix_tz(text)
            years = list(range(first, LAST_YEAR + 1, 3)) + [2024]
            for year in years:
                for moment in zone.transitions(year):
                    mid = (moment.local_before + moment.local_after) // 2
                    for local in range(mid - 3 * 3600, mid + 3 * 3600 + 1, 900):
                        civil = civil_from_unix_seconds(local)
                        naive = datetime(*civil, tzinfo=zi)
                        off0 = naive.utcoffset()
                        off1 = naive.replace(fold=1).utcoffset()
                        assert off0 is not None and off1 is not None
                        o0, o1 = int(off0.total_seconds()), int(off1.total_seconds())
                        status = (
                            "unique"
                            if o0 == o1
                            else ("ambiguous" if o0 > o1 else "nonexistent")
                        )
                        res = zone.resolve(local)
                        self.assertEqual(res.status, status, (name, civil))
                        self.assertEqual(res.choose(0), local - o0, (name, civil))
                        self.assertEqual(res.choose(1), local - o1, (name, civil))
                        checked[status] += 1
        self.assertGreater(checked["ambiguous"], 100)
        self.assertGreater(checked["nonexistent"], 100)
        self.assertGreater(checked["unique"], 1000)

    def test_whole_year_of_local_hours_and_folds_of_instants(self) -> None:
        """Every local hour of 2024 and the fold of every UTC half hour."""
        for name, text, _ in ZONES:
            if name not in ("America/New_York", "Europe/Dublin", "Australia/Sydney"):
                continue
            zi = self.zone(name)
            zone = parse_posix_tz(text)
            start = unix_seconds_from_civil(2024, 1, 1)
            for local in range(start, start + 366 * 86400, 3600):
                naive = datetime(*civil_from_unix_seconds(local), tzinfo=zi)
                o0 = naive.utcoffset()
                o1 = naive.replace(fold=1).utcoffset()
                assert o0 is not None and o1 is not None
                res = zone.resolve(local)
                self.assertEqual(res.choose(0), local - int(o0.total_seconds()))
                self.assertEqual(res.choose(1), local - int(o1.total_seconds()))
            for t in range(start, start + 366 * 86400, 1800):
                ref = datetime.fromtimestamp(t, zi)
                got = zone.to_local(t)
                self.assertEqual(got.fold, ref.fold, (name, t))
                self.assertEqual(
                    got.local_seconds,
                    unix_seconds_from_civil(
                        ref.year, ref.month, ref.day, ref.hour, ref.minute, ref.second
                    ),
                )
                self.assertEqual(got.abbreviation == zone.dst_name, got.is_dst)


if __name__ == "__main__":
    unittest.main()
