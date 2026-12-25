"""A shipped leap-second table and ISO 8601 calendar strings in UTC.

:class:`uncertis.measurement.frames.time_frames.LeapSecondTable` converts UTC through
a table the caller supplies. This module ships one such table as Python data,
the IANA copy of the IERS leap-second list, and reads and writes calendar
strings against it:

- :data:`IANA_LEAP_SECOND_TABLE` holds the 28 rows of the list (the initial
  offset of 10 s on 1972-01-01 and 27 leap seconds up to 37 s on 2017-01-01),
  the expiry date and the hash line exactly as printed in the file. Dates
  after the expiry are refused instead of extrapolated [EQ-MEAS-TIME-010].
- A negative leap second is handled by the conversion logic of the table (a
  synthetic table with ``allow_negative`` is the only way to exercise it,
  because none has occurred): the UTC readings it removes are refused
  [EQ-MEAS-TIME-011].
- :func:`parse_iso8601_utc` reads the extended format
  ``YYYY-MM-DDThh:mm:ss[.f]Z`` and accepts the second ``60`` only on a day
  whose end carries an inserted leap second; a local time without an offset
  and a non-zero offset are refused with explicit messages
  [EQ-MEAS-TIME-012].

The standard that defines the calendar format was not read here: the format
accepted is stated in the docstrings and is the library's own restriction.

References:
    [REF-IANA-LEAP-SECONDS-LIST], [REF-BIPM-TIME-METROLOGY]. Equations
    [EQ-MEAS-TIME-010], [EQ-MEAS-TIME-011], [EQ-MEAS-TIME-012].

"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core._checks import integer_at_least
from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement.frames.time_frames import LeapSecondTable

__all__ = [
    "IANA_LEAP_SECOND_ROWS",
    "IANA_LEAP_SECOND_TABLE",
    "LEAP_LIST_EXPIRES_NTP",
    "LEAP_LIST_LAST_UPDATE_NTP",
    "LEAP_LIST_PRINTED_HASH",
    "NTP_EPOCH",
    "UtcCalendar",
    "date_to_ntp",
    "leap_list_hash",
    "ntp_to_date",
    "parse_iso8601_utc",
    "tai_minus_utc",
    "tai_to_utc_calendar",
    "utc_calendar_to_tai",
    "utc_text_to_tai",
]

NTP_EPOCH: Final[str] = "1900-01-01T00:00:00 UTC (NTP seconds)"
"""Epoch label of the shipped table: NTP seconds, inserted seconds not counted."""

LEAP_LIST_LAST_UPDATE_NTP: Final[int] = 3992312697
"""Last update of the list in NTP seconds, as printed after ``#$``."""

LEAP_LIST_EXPIRES_NTP: Final[int] = 4023129600
"""Expiry of the list in NTP seconds, as printed after ``#@`` (2027-06-28)."""

LEAP_LIST_PRINTED_HASH: Final[str] = "a9bad145 84c31c70 758402aa b37bfd54 5923836a"
"""The hash line of the list as printed after ``#h``."""

IANA_LEAP_SECOND_ROWS: Final[tuple[tuple[int, int, str], ...]] = (
    (2272060800, 10, "1972-01-01"),
    (2287785600, 11, "1972-07-01"),
    (2303683200, 12, "1973-01-01"),
    (2335219200, 13, "1974-01-01"),
    (2366755200, 14, "1975-01-01"),
    (2398291200, 15, "1976-01-01"),
    (2429913600, 16, "1977-01-01"),
    (2461449600, 17, "1978-01-01"),
    (2492985600, 18, "1979-01-01"),
    (2524521600, 19, "1980-01-01"),
    (2571782400, 20, "1981-07-01"),
    (2603318400, 21, "1982-07-01"),
    (2634854400, 22, "1983-07-01"),
    (2698012800, 23, "1985-07-01"),
    (2776982400, 24, "1988-01-01"),
    (2840140800, 25, "1990-01-01"),
    (2871676800, 26, "1991-01-01"),
    (2918937600, 27, "1992-07-01"),
    (2950473600, 28, "1993-07-01"),
    (2982009600, 29, "1994-07-01"),
    (3029443200, 30, "1996-01-01"),
    (3076704000, 31, "1997-07-01"),
    (3124137600, 32, "1999-01-01"),
    (3345062400, 33, "2006-01-01"),
    (3439756800, 34, "2009-01-01"),
    (3550089600, 35, "2012-07-01"),
    (3644697600, 36, "2015-07-01"),
    (3692217600, 37, "2017-01-01"),
)
"""Rows ``(NTP seconds, TAI - UTC in s, UTC date)`` of the IANA leap-second list."""

_NTP_ORIGIN: Final[date] = date(1900, 1, 1)
_DAY: Final[int] = 86400


@_equation("EQ-MEAS-TIME-010")
@_scientific_method(
    "uncertis.ntp_to_date", operation="measurement.time.ntp_date_conversion"
)
def ntp_to_date(ntp_seconds: int) -> date:
    """Return the calendar date of an NTP timestamp on a day boundary.

    Args:
        ntp_seconds: Seconds since 1900-01-01T00:00:00, a multiple of 86400.

    Returns:
        The date whose midnight is the timestamp.

    Raises:
        ValueError: If the value is not a whole number of days.

    References:
        [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

    """
    days, rest = divmod(int(ntp_seconds), _DAY)
    if rest:
        raise ValueError("an NTP timestamp on a day boundary is required")
    return _NTP_ORIGIN + timedelta(days=days)


@_equation("EQ-MEAS-TIME-010")
@_scientific_method(
    "uncertis.date_to_ntp", operation="measurement.time.ntp_date_conversion"
)
def date_to_ntp(day: date) -> int:
    """Return the NTP seconds of the midnight that starts a date.

    Args:
        day: Calendar date.

    Returns:
        ``86400`` times the number of days since 1900-01-01.

    References:
        [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

    """
    return (day - _NTP_ORIGIN).days * _DAY


@_equation("EQ-MEAS-TIME-010")
@_source("REF-IANA-LEAP-SECONDS-LIST", where=None, relation="background")
@_scientific_method(
    "uncertis.leap_list_hash", operation="measurement.time.leap_second_table"
)
def leap_list_hash(
    rows: tuple[tuple[int, int, str], ...] = IANA_LEAP_SECOND_ROWS,
    *,
    last_update_ntp: int = LEAP_LIST_LAST_UPDATE_NTP,
    expires_ntp: int = LEAP_LIST_EXPIRES_NTP,
) -> str:
    """Return the SHA-1 of the list in the five-group form of the file.

    The digest is taken over the decimal texts of the last update, the expiry
    and then each pair of NTP seconds and offset, concatenated without
    separators. This recipe was not read from the documentation of the list
    (its readme was not available); it is accepted here only because it
    reproduces the hash line printed in the file.

    Args:
        rows: Rows ``(NTP seconds, offset, date text)``.
        last_update_ntp: Last-update timestamp.
        expires_ntp: Expiry timestamp.

    Returns:
        Five groups of eight lower-case hexadecimal digits separated by
        blanks.

    Raises:
        TypeError: If an integer is expected and something else is given.

    References:
        [EQ-MEAS-TIME-010], [REF-IANA-LEAP-SECONDS-LIST].

    """
    integer_at_least(last_update_ntp, "last_update_ntp", 0)
    integer_at_least(expires_ntp, "expires_ntp", 0)
    text = f"{last_update_ntp}{expires_ntp}" + "".join(f"{n}{d}" for n, d, _ in rows)
    hexdigest = hashlib.sha1(text.encode("ascii"), usedforsecurity=False).hexdigest()
    return " ".join(hexdigest[i : i + 8] for i in range(0, 40, 8))


@_equation("EQ-MEAS-TIME-010")
def _build_table() -> LeapSecondTable:
    """Build the table from the module data.

    Returns:
        The table with the NTP epoch; the instant of expiry is excluded
        from the validity.

    References:
        [EQ-MEAS-TIME-010]. No mathematical equation is evaluated.

    """
    entries = tuple((float(n), float(d)) for n, d, _ in IANA_LEAP_SECOND_ROWS)
    return LeapSecondTable(NTP_EPOCH, entries, float(LEAP_LIST_EXPIRES_NTP - 1))


IANA_LEAP_SECOND_TABLE: Final[LeapSecondTable] = _build_table()
"""``TAI - UTC`` from 1972-01-01 up to, excluding, the expiry 2027-06-28."""


@_equation("EQ-MEAS-TIME-010")
@_scientific_method(
    "uncertis.tai_minus_utc", operation="measurement.time.leap_second_offset"
)
def tai_minus_utc(day: date, table: LeapSecondTable = IANA_LEAP_SECOND_TABLE) -> float:
    """Return ``TAI - UTC`` in seconds at the start of a UTC date.

    Args:
        day: Calendar date (the offset at its first second).
        table: Table on the NTP epoch; the shipped one by default.

    Returns:
        The offset in seconds.

    Raises:
        ValueError: If the date precedes 1972-01-01 or is not before the
            expiry of the table, so that a later leap second cannot be
            excluded.

    References:
        [EQ-MEAS-TIME-010].

    """
    return table.utc_to_tai_offset(float(date_to_ntp(day)))


_ISO = re.compile(
    r"(?P<y>\d{4})-(?P<mo>\d{2})-(?P<d>\d{2})T"
    r"(?P<h>\d{2}):(?P<mi>\d{2}):(?P<s>\d{2})"
    r"(?:[.,](?P<f>\d+))?(?P<z>Z|[+-]\d{2}(?::?\d{2})?)?"
)


@dataclass(frozen=True)
class UtcCalendar:
    """A UTC calendar reading, with the second ``60`` of a leap-second day.

    Attributes:
        day: Calendar date.
        hour: Hour 0 to 23.
        minute: Minute 0 to 59.
        second: Whole second 0 to 60; 60 only as the inserted second.
        fraction: Fraction of the second in ``[0, 1)``, as a float, so
            resolved to about a microsecond at present dates.

    Raises:
        ValueError: If a field is out of range.

    References:
        [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

    """

    day: date
    hour: int
    minute: int
    second: int
    fraction: float = 0.0

    @_equation("EQ-MEAS-TIME-012")
    def __post_init__(self) -> None:
        """Validate the ranges of the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        if not (0 <= self.hour <= 23 and 0 <= self.minute <= 59):
            raise ValueError("hour must be 0..23 and minute 0..59")
        if not 0 <= self.second <= 60:
            raise ValueError("second must be 0..60")
        if not 0.0 <= self.fraction < 1.0:
            raise ValueError("fraction must be in [0, 1)")

    @_equation("EQ-MEAS-TIME-012")
    def isoformat(self) -> str:
        """Return the extended-format string with the designator ``Z``.

        Returns:
            For example ``"2016-12-31T23:59:60Z"``; a non-zero fraction is
            written with six digits, rounded to the nearest microsecond and
            held at ``.999999`` when it would round up to a whole second.

        References:
            [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

        """
        text = (
            f"{self.day.isoformat()}T{self.hour:02d}:{self.minute:02d}:"
            f"{self.second:02d}"
        )
        if self.fraction:
            micro = min(round(self.fraction * 1e6), 999999)
            text += f".{micro:06d}"
        return text + "Z"


@_equation("EQ-MEAS-TIME-011")
@_equation("EQ-MEAS-TIME-012")
@_scientific_method(
    "uncertis.parse_iso8601_utc", operation="measurement.time.utc_calendar_conversion"
)
def parse_iso8601_utc(
    text: str, table: LeapSecondTable | None = IANA_LEAP_SECOND_TABLE
) -> UtcCalendar:
    """Parse ``YYYY-MM-DDThh:mm:ss[.f]Z`` as a UTC reading.

    The accepted designators of the zone are ``Z``, ``+00:00``, ``+0000`` and
    ``+00``. The second ``60`` is accepted only as 23:59:60 on a day whose end
    carries a one-second insertion in ``table``.

    Args:
        text: The calendar string.
        table: Table used to decide which days have a leap second; with
            ``None`` the second ``60`` is refused.

    Returns:
        The reading.

    Raises:
        ValueError: For another format, a local time without an offset, a
            non-zero offset, an impossible date or time, hour 24, or a
            second ``60`` on a day without an inserted second.

    References:
        [EQ-MEAS-TIME-012], [EQ-MEAS-TIME-011].

    """
    if not isinstance(text, str):
        raise ValueError("a calendar string is required")
    match = _ISO.fullmatch(text.strip())
    if match is None:
        raise ValueError(
            f"{text!r} is not YYYY-MM-DDThh:mm:ss[.f]Z (extended format only)"
        )
    zone = match["z"]
    if zone is None:
        raise ValueError(
            f"{text!r} is a local time without an offset; append Z for UTC or "
            "give the offset"
        )
    if zone not in ("Z", "+00:00", "+0000", "+00"):
        raise ValueError(
            f"offset {zone} is not UTC; convert the reading to UTC explicitly "
            "before parsing"
        )
    hour, minute, second = int(match["h"]), int(match["mi"]), int(match["s"])
    if hour == 24:
        raise ValueError("hour 24 is not accepted")
    try:
        day = date(int(match["y"]), int(match["mo"]), int(match["d"]))
    except ValueError as error:
        raise ValueError(f"impossible date in {text!r}: {error}") from error
    fraction = float("0." + match["f"]) if match["f"] else 0.0
    calendar = UtcCalendar(day, hour, minute, second, fraction)
    _check_leap_day(calendar, table)
    return calendar


@_equation("EQ-MEAS-TIME-011")
def _step_at_midnight(table: LeapSecondTable, midnight: float) -> float:
    """Return the offset change ``d_k - d_(k-1)`` at a threshold, or 0.

    Args:
        table: Leap-second table.
        midnight: UTC reading of a midnight in table seconds.

    Returns:
        The size of the step whose threshold equals ``midnight``; zero when
        there is none (including the first entry).

    References:
        [EQ-MEAS-TIME-011]. No mathematical equation is evaluated.

    """
    for index, (threshold, delta) in enumerate(table.entries):
        if threshold == midnight and index > 0:
            return delta - table.entries[index - 1][1]
    return 0.0


@_equation("EQ-MEAS-TIME-011")
@_equation("EQ-MEAS-TIME-012")
def _check_leap_day(calendar: UtcCalendar, table: LeapSecondTable | None) -> None:
    """Refuse the second 60 off a leap-second day.

    Args:
        calendar: Reading to check.
        table: Table deciding which days carry an insertion.

    Raises:
        ValueError: If ``second == 60`` and the day does not end in a one-
            second insertion, or if the reading is in a second removed by a
            negative leap second.

    References:
        [EQ-MEAS-TIME-012], [EQ-MEAS-TIME-011].

    """
    if table is not None and (calendar.hour, calendar.minute, calendar.second) == (
        23,
        59,
        59,
    ):
        midnight = float(date_to_ntp(calendar.day) + _DAY)
        if _step_at_midnight(table, midnight) < 0.0:
            raise ValueError(
                f"{calendar.day.isoformat()} ends one second early: a negative "
                "leap second removes 23:59:59"
            )
    if calendar.second != 60:
        return
    if (calendar.hour, calendar.minute) != (23, 59):
        raise ValueError("the second 60 exists only as 23:59:60")
    if table is None:
        raise ValueError("the second 60 needs a leap-second table to be checked")
    midnight = float(date_to_ntp(calendar.day) + _DAY)
    if _step_at_midnight(table, midnight) != 1.0:
        raise ValueError(
            f"{calendar.day.isoformat()} does not end with an inserted leap "
            "second in the table"
        )


@_equation("EQ-MEAS-TIME-012")
def _ntp_of(calendar: UtcCalendar) -> float:
    """Return the UTC reading in NTP seconds, an inserted second not counted.

    Args:
        calendar: A reading with ``second < 60``.

    Returns:
        Seconds since 1900-01-01T00:00:00.

    References:
        [EQ-MEAS-TIME-012]. No mathematical equation is evaluated.

    """
    whole = (
        date_to_ntp(calendar.day)
        + calendar.hour * 3600
        + calendar.minute * 60
        + calendar.second
    )
    return whole + calendar.fraction


@_equation("EQ-MEAS-TIME-010")
@_equation("EQ-MEAS-TIME-011")
@_equation("EQ-MEAS-TIME-012")
@_scientific_method(
    "uncertis.utc_calendar_to_tai", operation="measurement.time.utc_calendar_conversion"
)
def utc_calendar_to_tai(
    calendar: UtcCalendar, table: LeapSecondTable = IANA_LEAP_SECOND_TABLE
) -> TimeStamp:
    """Convert a UTC calendar reading to a TAI timestamp.

    The result counts TAI seconds from the table epoch (``1900-01-01``
    reading of the same calendar, TAI scale). The inserted second 23:59:60
    starts ``d_(k-1)`` after the midnight reading of the next day.

    Args:
        calendar: The reading.
        table: Leap-second table on the NTP epoch.

    Returns:
        A TAI timestamp on the epoch of the table.

    Raises:
        ValueError: If the reading is outside the validity of the table,
            on a day without the claimed leap second, or in a second removed
            by a negative leap second.

    References:
        [EQ-MEAS-TIME-010], [EQ-MEAS-TIME-011], [EQ-MEAS-TIME-012].

    """
    _check_leap_day(calendar, table)
    if calendar.second == 60:
        midnight = float(date_to_ntp(calendar.day) + _DAY)
        # the insertion starts at the TAI reading midnight + d_(k-1)
        before = table.utc_to_tai_offset(midnight - 1.0)
        return TimeStamp(
            midnight + before + calendar.fraction, TimeScale.TAI, table.epoch
        )
    ntp = _ntp_of(calendar)
    return TimeStamp(ntp + table.utc_to_tai_offset(ntp), TimeScale.TAI, table.epoch)


@_equation("EQ-MEAS-TIME-010")
@_equation("EQ-MEAS-TIME-012")
@_scientific_method(
    "uncertis.utc_text_to_tai", operation="measurement.time.utc_to_tai_conversion"
)
def utc_text_to_tai(
    text: str, table: LeapSecondTable = IANA_LEAP_SECOND_TABLE
) -> TimeStamp:
    """Parse a UTC calendar string and convert it to TAI.

    Args:
        text: Calendar string as for :func:`parse_iso8601_utc`.
        table: Leap-second table on the NTP epoch.

    Returns:
        The TAI timestamp.

    Raises:
        ValueError: If the string or the reading is refused.

    References:
        [EQ-MEAS-TIME-012], [EQ-MEAS-TIME-010].

    """
    return utc_calendar_to_tai(parse_iso8601_utc(text, table), table)


@_equation("EQ-MEAS-TIME-010")
@_equation("EQ-MEAS-TIME-012")
@_scientific_method(
    "uncertis.tai_to_utc_calendar", operation="measurement.time.utc_calendar_conversion"
)
def tai_to_utc_calendar(
    stamp: TimeStamp, table: LeapSecondTable = IANA_LEAP_SECOND_TABLE
) -> UtcCalendar:
    """Convert a TAI timestamp to a UTC calendar reading.

    A reading inside an inserted second becomes ``23:59:60`` of its day,
    which the plain table conversion refuses.

    Args:
        stamp: TAI timestamp on the epoch of the table.
        table: Leap-second table.

    Returns:
        The calendar reading.

    Raises:
        ValueError: If the stamp is not TAI on the table epoch, lies outside
            the validity, or an insertion larger than one second contains it.

    References:
        [EQ-MEAS-TIME-010], [EQ-MEAS-TIME-012].

    """
    if stamp.scale != TimeScale.TAI or stamp.epoch != table.epoch:
        raise ValueError("a TAI stamp on the epoch of the table is required")
    tai = stamp.seconds
    for index, (threshold, delta) in enumerate(table.entries):
        if index == 0:
            continue
        before = table.entries[index - 1][1]
        if threshold + before <= tai < threshold + delta:
            if delta - before != 1.0:
                raise ValueError("only one-second insertions have a calendar form")
            midnight = ntp_to_date(int(threshold)) - timedelta(days=1)
            return UtcCalendar(midnight, 23, 59, 60, tai - threshold - before)
    ntp = tai - table.tai_to_utc_offset(tai)
    whole = int(ntp // 1)
    days, rest = divmod(whole, _DAY)
    return UtcCalendar(
        _NTP_ORIGIN + timedelta(days=days),
        rest // 3600,
        rest % 3600 // 60,
        rest % 60,
        ntp - whole,
    )
