"""ISO 8601 week dates, the basic format and time stamps with a UTC offset.

:mod:`uncertis.measurement.frames.leap_seconds` reads only the extended format in
UTC. This module adds, on top of the same leap-second table:

- week dates ``YYYY-Www-D`` and ``YYYYWwwD``: :func:`iso_week_date`,
  :func:`date_from_week` and :func:`weeks_in_iso_year` [EQ-MEAS-TIME-040];
- the basic format (no separators) for dates, week dates and times, next to the
  extended one: :func:`parse_iso8601_date`, :func:`format_iso8601_date`
  [EQ-MEAS-TIME-041];
- time stamps with a non-zero offset ``+hh:mm``, ``+hhmm`` or ``+hh``:
  :class:`OffsetReading`, :func:`parse_iso8601`, :func:`offset_text_to_tai` and
  :func:`tai_to_offset_text`, including the second ``60`` that a local reading
  shows when the UTC instant is an inserted leap second [EQ-MEAS-TIME-042].

The calendar rules (Gregorian calendar, weeks that begin on Monday, week 1 as
the week of 4 January) are classical rules that were not read from the
standard here; they are checked against the standard library ``datetime`` over
every day of 1900 to 2100 in the tests. The accepted and written layouts are
the library's own restriction: the standard was not read, so a layout it may
allow (reduced precision, ordinal dates, a comma sign other than the decimal
mark, an offset ``-00:00``) is refused rather than guessed, and the extended
and the basic layout are never mixed in one string.

References:
    [EQ-MEAS-TIME-040], [EQ-MEAS-TIME-041], [EQ-MEAS-TIME-042],
    [EQ-MEAS-TIME-012], [REF-IANA-LEAP-SECONDS-LIST].

"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.core.timescales import TimeStamp
from uncertis.measurement.frames.leap_seconds import (
    IANA_LEAP_SECOND_TABLE,
    UtcCalendar,
    _check_leap_day,
    tai_to_utc_calendar,
    utc_calendar_to_tai,
)
from uncertis.measurement.frames.time_frames import LeapSecondTable

__all__ = [
    "OffsetReading",
    "WeekDate",
    "date_from_week",
    "format_iso8601_date",
    "iso_week_date",
    "offset_text_to_tai",
    "parse_iso8601",
    "parse_iso8601_date",
    "tai_to_offset_text",
    "weeks_in_iso_year",
]

_DATE_EXTENDED = re.compile(
    r"(?:(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})"
    r"|(?P<wy>\d{4})-W(?P<w>\d{2})-(?P<wd>\d))"
)
_DATE_BASIC = re.compile(
    r"(?:(?P<y>\d{4})(?P<mo>\d{2})(?P<d>\d{2})|(?P<wy>\d{4})W(?P<w>\d{2})(?P<wd>\d))"
)
_TIME_EXTENDED = re.compile(
    r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})(?:\.(?P<f>\d+))?"
    r"(?P<z>Z|[+-]\d{2}(?::\d{2})?)?"
)
_TIME_BASIC = re.compile(
    r"(?P<h>\d{2})(?P<mi>\d{2})(?P<s>\d{2})(?:\.(?P<f>\d+))?"
    r"(?P<z>Z|[+-]\d{2}(?:\d{2})?)?"
)


@dataclass(frozen=True)
class WeekDate:
    """An ISO 8601 week date.

    Attributes:
        year: The week-numbering year, which differs from the calendar year
            for a few days around 1 January.
        week: Week number 1 to 52 or 53.
        weekday: Day of the week, 1 for Monday to 7 for Sunday.

    References:
        [EQ-MEAS-TIME-040]. No mathematical equation is evaluated.

    """

    year: int
    week: int
    weekday: int


@_equation("EQ-MEAS-TIME-040")
def _weekday(day: date) -> int:
    """Return the day of the week, 1 for Monday to 7 for Sunday.

    Args:
        day: Calendar date.

    Returns:
        ``(ordinal - 1) mod 7 + 1``, using that the proleptic Gregorian ordinal
        1 (0001-01-01) is a Monday.

    References:
        [EQ-MEAS-TIME-040].

    """
    return (day.toordinal() - 1) % 7 + 1


@_equation("EQ-MEAS-TIME-040")
@_scientific_method(
    "uncertis.iso_week_date", operation="measurement.time.calendar_week_date"
)
def iso_week_date(day: date) -> WeekDate:
    """Return the ISO 8601 week date of a calendar date.

    The week-numbering year of a date is the calendar year of the Thursday of
    its week, and the week number counts the weeks from the one that contains
    the first Thursday of that year (derived here, equal to the rule "week 1
    contains 4 January").

    Args:
        day: Calendar date.

    Returns:
        The week-numbering year, the week number and the weekday.

    Raises:
        ValueError: If the Thursday of the week lies outside the years 1 to
            9999.

    References:
        [EQ-MEAS-TIME-040].

    """
    weekday = _weekday(day)
    try:
        thursday = day + timedelta(days=4 - weekday)
    except OverflowError as error:
        raise ValueError("the week of this date leaves the supported years") from error
    week = (thursday - date(thursday.year, 1, 1)).days // 7 + 1
    return WeekDate(thursday.year, week, weekday)


@_equation("EQ-MEAS-TIME-040")
@_scientific_method(
    "uncertis.weeks_in_iso_year", operation="measurement.time.iso_weeks_per_year"
)
def weeks_in_iso_year(year: int) -> int:
    """Return the number of weeks, 52 or 53, of a week-numbering year.

    Args:
        year: Week-numbering year.

    Returns:
        The week number of 28 December, which always lies in the last week of
        the year (derived here: the Monday of week 1 of the next year lies
        between 29 December and 4 January because that week contains 4
        January, so the last week begins between 22 and 28 December).

    References:
        [EQ-MEAS-TIME-040].

    """
    return iso_week_date(date(year, 12, 28)).week


@_equation("EQ-MEAS-TIME-040")
@_scientific_method(
    "uncertis.date_from_week", operation="measurement.time.iso_week_to_date"
)
def date_from_week(year: int, week: int, weekday: int) -> date:
    """Return the calendar date of an ISO 8601 week date.

    Args:
        year: Week-numbering year.
        week: Week number, at most :func:`weeks_in_iso_year`.
        weekday: 1 for Monday to 7 for Sunday.

    Returns:
        The Monday of week 1 (the Monday on or before 4 January) plus
        ``7 (week - 1) + (weekday - 1)`` days.

    Raises:
        ValueError: If the week or the weekday does not exist in that year, or
            the date leaves the supported years.

    References:
        [EQ-MEAS-TIME-040].

    """
    if not 1 <= weekday <= 7:
        raise ValueError("the weekday must be 1 (Monday) to 7 (Sunday)")
    try:
        if not 1 <= week <= weeks_in_iso_year(year):
            raise ValueError(f"week {week} does not exist in the year {year}")
        january_4 = date(year, 1, 4)
        monday = january_4 - timedelta(days=_weekday(january_4) - 1)
        return monday + timedelta(days=7 * (week - 1) + weekday - 1)
    except OverflowError as error:
        raise ValueError("the week date leaves the supported years") from error


@_equation("EQ-MEAS-TIME-040")
@_equation("EQ-MEAS-TIME-041")
@_scientific_method(
    "uncertis.format_iso8601_date", operation="measurement.time.iso8601_date_text"
)
def format_iso8601_date(day: date, *, basic: bool = False, week: bool = False) -> str:
    """Write a calendar date, as a calendar date or as a week date.

    Args:
        day: Calendar date.
        basic: Use the basic layout without separators.
        week: Write the week date instead of the calendar date.

    Returns:
        ``YYYY-MM-DD``, ``YYYYMMDD``, ``YYYY-Www-D`` or ``YYYYWwwD``.

    References:
        [EQ-MEAS-TIME-040], [EQ-MEAS-TIME-041].

    """
    if week:
        wd = iso_week_date(day)
        if basic:
            return f"{wd.year:04d}W{wd.week:02d}{wd.weekday}"
        return f"{wd.year:04d}-W{wd.week:02d}-{wd.weekday}"
    if basic:
        return f"{day.year:04d}{day.month:02d}{day.day:02d}"
    return f"{day.year:04d}-{day.month:02d}-{day.day:02d}"


@_equation("EQ-MEAS-TIME-040")
@_equation("EQ-MEAS-TIME-041")
@_scientific_method(
    "uncertis.parse_iso8601_date", operation="measurement.time.iso8601_date_text"
)
def parse_iso8601_date(text: str) -> date:
    """Read a calendar date or a week date in the extended or basic layout.

    Args:
        text: ``YYYY-MM-DD``, ``YYYYMMDD``, ``YYYY-Www-D`` or ``YYYYWwwD``.

    Returns:
        The calendar date.

    Raises:
        ValueError: For any other layout, an impossible date or a week that
            does not exist in its year.

    References:
        [EQ-MEAS-TIME-040], [EQ-MEAS-TIME-041].

    """
    if not isinstance(text, str):
        raise ValueError("a date string is required")
    pattern = _DATE_EXTENDED if "-" in text else _DATE_BASIC
    match = pattern.fullmatch(text.strip())
    if match is None:
        raise ValueError(
            f"{text!r} is not YYYY-MM-DD, YYYYMMDD, YYYY-Www-D or YYYYWwwD"
        )
    if match["y"] is not None:
        try:
            return date(int(match["y"]), int(match["mo"]), int(match["d"]))
        except ValueError as error:
            raise ValueError(f"impossible date in {text!r}: {error}") from error
    return date_from_week(int(match["wy"]), int(match["w"]), int(match["wd"]))


@_equation("EQ-MEAS-TIME-041")
def _offset_minutes(zone: str, text: str) -> int:
    """Convert an offset designator to signed minutes.

    Args:
        zone: ``Z``, ``+hh``, ``+hh:mm`` or ``+hhmm`` with either sign.
        text: The whole string, for the messages.

    Returns:
        Minutes east of UTC.

    Raises:
        ValueError: If the offset is ``-00:00`` or beyond 23:59.

    References:
        [EQ-MEAS-TIME-041]. No mathematical equation is evaluated.

    """
    if zone == "Z":
        return 0
    digits = zone[1:].replace(":", "")
    hours = int(digits[:2])
    minutes = int(digits[2:]) if len(digits) > 2 else 0
    if hours > 23 or minutes > 59:
        raise ValueError(f"offset {zone} in {text!r} is out of range")
    if zone[0] == "-" and hours == 0 and minutes == 0:
        raise ValueError(
            f"offset {zone} in {text!r} is refused: write Z or +00:00 for UTC"
        )
    total = hours * 60 + minutes
    return -total if zone[0] == "-" else total


@_equation("EQ-MEAS-TIME-042")
def _shift_minutes(day: date, hour: int, minute: int, minutes: int) -> datetime:
    """Return the minute ``day hour:minute`` moved by ``minutes``.

    Args:
        day: Calendar date.
        hour: Hour 0 to 23.
        minute: Minute 0 to 59.
        minutes: Signed shift in minutes.

    Returns:
        The shifted naive date and time at minute resolution.

    Raises:
        ValueError: If the result leaves the supported years.

    References:
        [EQ-MEAS-TIME-042]. No mathematical equation is evaluated.

    """
    try:
        start = datetime(day.year, day.month, day.day, hour, minute)
        return start + timedelta(minutes=minutes)
    except OverflowError as error:
        raise ValueError("the shifted reading leaves the supported years") from error


@dataclass(frozen=True)
class OffsetReading:
    """A local calendar reading with its offset from UTC.

    The reading is the civil time of a place whose clock is ``offset_minutes``
    ahead of UTC. A second ``60`` is allowed in the fields; whether it is a
    real inserted second is decided when the reading is converted to UTC.

    Attributes:
        day: Local calendar date.
        hour: Local hour 0 to 23.
        minute: Local minute 0 to 59.
        second: Local second 0 to 60.
        fraction: Fraction of the second in ``[0, 1)``.
        offset_minutes: Minutes east of UTC, strictly between -1440 and 1440.

    Raises:
        ValueError: If a field is out of range.

    References:
        [EQ-MEAS-TIME-042]. No mathematical equation is evaluated.

    """

    day: date
    hour: int
    minute: int
    second: int
    fraction: float = 0.0
    offset_minutes: int = 0

    @_equation("EQ-MEAS-TIME-042")
    def __post_init__(self) -> None:
        """Validate the ranges of the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-TIME-042]. No mathematical equation is evaluated.

        """
        if not (0 <= self.hour <= 23 and 0 <= self.minute <= 59):
            raise ValueError("hour must be 0..23 and minute 0..59")
        if not 0 <= self.second <= 60:
            raise ValueError("second must be 0..60")
        if not 0.0 <= self.fraction < 1.0:
            raise ValueError("fraction must be in [0, 1)")
        if not -1440 < self.offset_minutes < 1440:
            raise ValueError("the offset must be within one day of UTC")

    @_equation("EQ-MEAS-TIME-012")
    @_equation("EQ-MEAS-TIME-042")
    def to_utc(
        self, table: LeapSecondTable | None = IANA_LEAP_SECOND_TABLE
    ) -> UtcCalendar:
        """Convert the local reading to a UTC reading.

        Only the minute is shifted (by ``-offset_minutes``); the second and
        the fraction are kept, so a local second ``60`` stays ``60`` and is
        accepted only when the shifted minute is 23:59 of a day that ends in
        an inserted second of ``table``.

        Args:
            table: Leap-second table deciding which days carry an insertion;
                ``None`` refuses the second 60.

        Returns:
            The UTC reading.

        Raises:
            ValueError: If the reading is not a possible UTC reading.

        References:
            [EQ-MEAS-TIME-042], [EQ-MEAS-TIME-012].

        """
        moved = _shift_minutes(self.day, self.hour, self.minute, -self.offset_minutes)
        calendar = UtcCalendar(
            moved.date(), moved.hour, moved.minute, self.second, self.fraction
        )
        _check_leap_day(calendar, table)
        return calendar

    @classmethod
    @_equation("EQ-MEAS-TIME-042")
    def from_utc(cls, calendar: UtcCalendar, offset_minutes: int) -> OffsetReading:
        """Express a UTC reading as the local reading of an offset.

        Args:
            calendar: The UTC reading, possibly 23:59:60.
            offset_minutes: Minutes east of UTC.

        Returns:
            The local reading, with the minute shifted by ``+offset_minutes``.

        References:
            [EQ-MEAS-TIME-042].

        """
        moved = _shift_minutes(
            calendar.day, calendar.hour, calendar.minute, offset_minutes
        )
        return cls(
            moved.date(),
            moved.hour,
            moved.minute,
            calendar.second,
            calendar.fraction,
            offset_minutes,
        )

    @_equation("EQ-MEAS-TIME-041")
    @_equation("EQ-MEAS-TIME-042")
    @_scientific_method(
        "uncertis.offset_reading.isoformat",
        operation="measurement.time.format_timestamp",
    )
    def isoformat(self, *, basic: bool = False, week: bool = False) -> str:
        """Write the reading with its offset.

        Args:
            basic: Use the basic layout without separators.
            week: Write the date as a week date.

        Returns:
            For example ``2016-12-31T23:59:60Z``, ``20170101T052959+0530``
            or ``2016-W52-7T05:29:59+05:30``. The fraction has six digits
            (rounded, and capped at ``.999999``).

        References:
            [EQ-MEAS-TIME-041], [EQ-MEAS-TIME-042].

        """
        text = format_iso8601_date(self.day, basic=basic, week=week) + "T"
        sep = "" if basic else ":"
        text += f"{self.hour:02d}{sep}{self.minute:02d}{sep}{self.second:02d}"
        if self.fraction:
            micro = min(round(self.fraction * 1_000_000), 999_999)
            text += f".{micro:06d}"
        if self.offset_minutes == 0:
            return text + "Z"
        sign = "+" if self.offset_minutes > 0 else "-"
        hours, minutes = divmod(abs(self.offset_minutes), 60)
        return text + f"{sign}{hours:02d}{sep}{minutes:02d}"


@_equation("EQ-MEAS-TIME-040")
@_equation("EQ-MEAS-TIME-041")
@_equation("EQ-MEAS-TIME-042")
@_scientific_method(
    "uncertis.parse_iso8601", operation="measurement.time.parse_timestamp"
)
def parse_iso8601(text: str) -> OffsetReading:
    """Read ``<date>T<time><offset>`` in the extended or the basic layout.

    The date is a calendar date or a week date; the time is ``hh:mm:ss[.f]``
    (extended) or ``hhmmss[.f]`` (basic); the designator is required and is
    ``Z``, ``+hh``, ``+hh:mm`` (extended) or ``+hhmm`` (basic) with either
    sign. The second ``60`` is accepted here as a field; whether it is a real
    leap second is checked by :meth:`OffsetReading.to_utc`.

    Args:
        text: The string.

    Returns:
        The local reading with its offset.

    Raises:
        ValueError: For another layout, a mixed layout, a local time without
            an offset, hour 24, an impossible date or an offset ``-00:00``.

    References:
        [EQ-MEAS-TIME-040], [EQ-MEAS-TIME-041], [EQ-MEAS-TIME-042].

    """
    if not isinstance(text, str):
        raise ValueError("a time-stamp string is required")
    stripped = text.strip()
    date_text, separator, time_text = stripped.partition("T")
    if not separator:
        raise ValueError(f"{text!r} has no time part after the letter T")
    day = parse_iso8601_date(date_text)
    extended = "-" in date_text
    match = (_TIME_EXTENDED if extended else _TIME_BASIC).fullmatch(time_text)
    if match is None:
        layout = "extended" if extended else "basic"
        raise ValueError(f"the time of {text!r} is not in the {layout} layout")
    zone = match["z"]
    if zone is None:
        raise ValueError(
            f"{text!r} is a local time without an offset; append Z for UTC or "
            "give the offset"
        )
    hour = int(match["h"])
    if hour == 24:
        raise ValueError("hour 24 is not accepted")
    fraction = float("0." + match["f"]) if match["f"] else 0.0
    return OffsetReading(
        day,
        hour,
        int(match["mi"]),
        int(match["s"]),
        fraction,
        _offset_minutes(zone, text),
    )


@_equation("EQ-MEAS-TIME-012")
@_equation("EQ-MEAS-TIME-042")
@_scientific_method(
    "uncertis.offset_text_to_tai",
    operation="measurement.time.offset_timestamp_conversion",
)
def offset_text_to_tai(
    text: str, table: LeapSecondTable = IANA_LEAP_SECOND_TABLE
) -> TimeStamp:
    """Parse a time stamp with an offset and convert it to TAI.

    Args:
        text: String as for :func:`parse_iso8601`.
        table: Leap-second table on the NTP epoch.

    Returns:
        The TAI timestamp on the epoch of the table.

    Raises:
        ValueError: If the string or the reading is refused.

    References:
        [EQ-MEAS-TIME-042], [EQ-MEAS-TIME-012].

    """
    return utc_calendar_to_tai(parse_iso8601(text).to_utc(table), table)


@_equation("EQ-MEAS-TIME-012")
@_equation("EQ-MEAS-TIME-042")
@_scientific_method(
    "uncertis.tai_to_offset_text",
    operation="measurement.time.offset_timestamp_conversion",
)
def tai_to_offset_text(
    stamp: TimeStamp,
    offset_minutes: int,
    *,
    basic: bool = False,
    week: bool = False,
    table: LeapSecondTable = IANA_LEAP_SECOND_TABLE,
) -> str:
    """Write a TAI timestamp as a local reading with an offset.

    Args:
        stamp: TAI timestamp on the epoch of the table.
        offset_minutes: Minutes east of UTC of the local clock.
        basic: Use the basic layout without separators.
        week: Write the date as a week date.
        table: Leap-second table.

    Returns:
        The string, for example ``20170101T052959+0530``.

    Raises:
        ValueError: If the stamp is outside the table or inside a leap second
            larger than one second.

    References:
        [EQ-MEAS-TIME-042], [EQ-MEAS-TIME-012].

    """
    calendar = tai_to_utc_calendar(stamp, table)
    return OffsetReading.from_utc(calendar, offset_minutes).isoformat(
        basic=basic, week=week
    )
