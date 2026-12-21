"""ISO 8601 ordinal dates and dates of reduced precision, as intervals of days.

:mod:`uncertis.measurement.frames.time_calendar` reads calendar dates and week dates.
This module adds the two remaining date layouts of the standard that a record
can carry:

- ordinal dates ``YYYY-DDD`` and ``YYYYDDD``, the day of the year:
  :func:`ordinal_date`, :func:`date_from_ordinal_date`,
  :func:`parse_ordinal_date` and :func:`format_ordinal_date`
  [EQ-MEAS-TIME-060];
- dates of reduced precision ``YYYY-MM`` (a month), ``YYYY`` (a year) and
  ``YY`` (a century), read as the interval of days they cover:
  :class:`DayInterval`, :func:`parse_reduced_date` and
  :func:`format_reduced_date` [EQ-MEAS-TIME-061].

The calendar rules (proleptic Gregorian calendar, leap year when divisible by 4
and not by 100 unless by 400, the century ``YY`` meaning the years ``YY00`` to
``YY99``) are classical rules that were not read from the standard here; they
are checked against the standard library ``datetime`` over every day of 1900 to
2100 in the tests. The accepted layouts are the library's own restriction: the
basic layout ``YYYYMM`` (which the standard does not allow, because it reads
like ``YYMMDD``), a century before the year 100, signs, spaces and non-ASCII
digits are refused rather than guessed.

References:
    [EQ-MEAS-TIME-060], [EQ-MEAS-TIME-061], [EQ-MEAS-TIME-040].

"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.frames._shared import is_leap as _is_leap

__all__ = [
    "DayInterval",
    "OrdinalDate",
    "date_from_ordinal_date",
    "days_in_year",
    "format_ordinal_date",
    "format_reduced_date",
    "month_interval",
    "ordinal_date",
    "parse_ordinal_date",
    "parse_reduced_date",
    "year_interval",
]

_ORDINAL_EXTENDED = re.compile(r"([0-9]{4})-([0-9]{3})", re.ASCII)
_ORDINAL_BASIC = re.compile(r"([0-9]{4})([0-9]{3})", re.ASCII)
_MONTH = re.compile(r"([0-9]{4})-([0-9]{2})", re.ASCII)
_YEAR = re.compile(r"[0-9]{4}", re.ASCII)
_CENTURY = re.compile(r"[0-9]{2}", re.ASCII)


@dataclass(frozen=True)
class OrdinalDate:
    """An ISO 8601 ordinal date.

    Attributes:
        year: Calendar year 1 to 9999.
        day: Day of the year, 1 for 1 January up to 365 or 366.

    References:
        [EQ-MEAS-TIME-060]. No mathematical equation is evaluated.

    """

    year: int
    day: int


@dataclass(frozen=True)
class DayInterval:
    """A closed interval of calendar days, the meaning of a reduced date.

    Attributes:
        first: First day of the interval.
        last: Last day of the interval, not before ``first``.

    Raises:
        ValueError: If ``last`` lies before ``first``.

    References:
        [EQ-MEAS-TIME-061]. No mathematical equation is evaluated.

    """

    first: date
    last: date

    @_equation("EQ-MEAS-TIME-061")
    def __post_init__(self) -> None:
        """Check the order of the two ends.

        Raises:
            ValueError: If ``last`` lies before ``first``.

        References:
            [EQ-MEAS-TIME-061]. No mathematical equation is evaluated.

        """
        if self.last < self.first:
            raise ValueError("the last day lies before the first day")

    @property
    @_equation("EQ-MEAS-TIME-061")
    def days(self) -> int:
        """Return the number of days in the interval.

        Returns:
            ``last - first + 1``, counting both ends.

        References:
            [EQ-MEAS-TIME-061].

        """
        return (self.last - self.first).days + 1

    @_equation("EQ-MEAS-TIME-061")
    def contains(self, day: date) -> bool:
        """Return whether a day lies in the interval.

        Args:
            day: Calendar date.

        Returns:
            ``True`` when ``first <= day <= last``.

        References:
            [EQ-MEAS-TIME-061]. No mathematical equation is evaluated.

        """
        return self.first <= day <= self.last


@_equation("EQ-MEAS-TIME-060")
def _check_year(year: int) -> int:
    """Return the year when it is supported by ``datetime.date``.

    Args:
        year: Calendar year.

    Returns:
        The same year.

    Raises:
        ValueError: If the year is not an integer from 1 to 9999.

    References:
        [EQ-MEAS-TIME-060]. No mathematical equation is evaluated.

    """
    if isinstance(year, bool) or not isinstance(year, int) or not 1 <= year <= 9999:
        raise ValueError("the year must be an integer from 1 to 9999")
    return year


@_equation("EQ-MEAS-TIME-060")
@_scientific_method(
    "uncertis.days_in_year", operation="measurement.time.calendar_day_count"
)
def days_in_year(year: int) -> int:
    """Return the number of days of a calendar year.

    Args:
        year: Calendar year 1 to 9999.

    Returns:
        365, or 366 in a leap year.

    Raises:
        ValueError: For a year outside 1 to 9999.

    References:
        [EQ-MEAS-TIME-060].

    """
    return 366 if _is_leap(_check_year(year)) else 365


@_equation("EQ-MEAS-TIME-060")
@_scientific_method(
    "uncertis.ordinal_date", operation="measurement.time.ordinal_date_conversion"
)
def ordinal_date(day: date) -> OrdinalDate:
    """Return the year and the day of the year of a calendar date.

    Args:
        day: Calendar date.

    Returns:
        ``day - 1 January of the same year + 1``.

    References:
        [EQ-MEAS-TIME-060].

    """
    return OrdinalDate(day.year, (day - date(day.year, 1, 1)).days + 1)


@_equation("EQ-MEAS-TIME-060")
@_scientific_method(
    "uncertis.date_from_ordinal_date",
    operation="measurement.time.ordinal_date_conversion",
)
def date_from_ordinal_date(year: int, day_of_year: int) -> date:
    """Return the calendar date of a year and a day of the year.

    Args:
        year: Calendar year 1 to 9999.
        day_of_year: 1 for 1 January up to :func:`days_in_year`.

    Returns:
        1 January of the year plus ``day_of_year - 1`` days.

    Raises:
        ValueError: If the year is unsupported or the day does not exist in
            that year (for example 366 in a common year).

    References:
        [EQ-MEAS-TIME-060].

    """
    _check_year(year)
    if (
        isinstance(day_of_year, bool)
        or not isinstance(day_of_year, int)
        or not 1 <= day_of_year <= days_in_year(year)
    ):
        raise ValueError(f"day {day_of_year} does not exist in the year {year}")
    return date(year, 1, 1) + timedelta(days=day_of_year - 1)


@_equation("EQ-MEAS-TIME-060")
@_scientific_method(
    "uncertis.parse_ordinal_date", operation="measurement.time.ordinal_date_text"
)
def parse_ordinal_date(text: str) -> date:
    """Read an ordinal date ``YYYY-DDD`` or ``YYYYDDD``.

    Args:
        text: The date, in the extended or in the basic layout.

    Returns:
        The calendar date.

    Raises:
        ValueError: For any other layout or a day that does not exist.

    References:
        [EQ-MEAS-TIME-060].

    """
    match = _ORDINAL_EXTENDED.fullmatch(text) or _ORDINAL_BASIC.fullmatch(text)
    if match is None:
        raise ValueError(f"not an ordinal date YYYY-DDD or YYYYDDD: {text!r}")
    return date_from_ordinal_date(int(match.group(1)), int(match.group(2)))


@_equation("EQ-MEAS-TIME-060")
@_scientific_method(
    "uncertis.format_ordinal_date", operation="measurement.time.ordinal_date_text"
)
def format_ordinal_date(day: date, *, basic: bool = False) -> str:
    """Write a calendar date as an ordinal date.

    Args:
        day: Calendar date.
        basic: ``True`` for ``YYYYDDD``, ``False`` for ``YYYY-DDD``.

    Returns:
        The text, with the year in four digits and the day in three.

    References:
        [EQ-MEAS-TIME-060].

    """
    o = ordinal_date(day)
    return f"{o.year:04d}{'' if basic else '-'}{o.day:03d}"


@_equation("EQ-MEAS-TIME-061")
@_scientific_method(
    "uncertis.month_interval", operation="measurement.time.calendar_interval"
)
def month_interval(year: int, month: int) -> DayInterval:
    """Return the days of one calendar month.

    Args:
        year: Calendar year 1 to 9999.
        month: Month 1 to 12.

    Returns:
        The first and the last day of the month.

    Raises:
        ValueError: For an unsupported year or a month outside 1 to 12.

    References:
        [EQ-MEAS-TIME-061].

    """
    _check_year(year)
    if isinstance(month, bool) or not isinstance(month, int) or not 1 <= month <= 12:
        raise ValueError("the month must be an integer from 1 to 12")
    first = date(year, month, 1)
    following = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    return DayInterval(first, following - timedelta(days=1))


@_equation("EQ-MEAS-TIME-061")
@_scientific_method("uncertis.year_interval", operation="measurement.time.day_interval")
def year_interval(first_year: int, last_year: int | None = None) -> DayInterval:
    """Return the days from 1 January of a year to 31 December of a year.

    Args:
        first_year: First calendar year 1 to 9999.
        last_year: Last calendar year, ``first_year`` by default; a century
            is ``year_interval(100 k, 100 k + 99)``.

    Returns:
        The interval from 1 January of ``first_year`` to 31 December of
        ``last_year``.

    Raises:
        ValueError: For an unsupported year or ``last_year < first_year``.

    References:
        [EQ-MEAS-TIME-061].

    """
    last = first_year if last_year is None else last_year
    _check_year(first_year)
    _check_year(last)
    if last < first_year:
        raise ValueError("last_year lies before first_year")
    return DayInterval(date(first_year, 1, 1), date(last, 12, 31))


@_equation("EQ-MEAS-TIME-061")
@_scientific_method(
    "uncertis.parse_reduced_date", operation="measurement.time.reduced_date_text"
)
def parse_reduced_date(text: str) -> DayInterval:
    """Read a date of reduced precision as the interval of days it covers.

    Args:
        text: ``YYYY-MM`` (a month), ``YYYY`` (a year) or ``YY`` (a century,
            the years ``YY00`` to ``YY99``).

    Returns:
        The closed interval of days.

    Raises:
        ValueError: For any other layout, a month outside 01 to 12, year
            0000 or the century 00 (which would contain the year 0).

    References:
        [EQ-MEAS-TIME-061].

    """
    month = _MONTH.fullmatch(text)
    if month is not None:
        return month_interval(int(month.group(1)), int(month.group(2)))
    if _YEAR.fullmatch(text):
        return year_interval(int(text))
    if _CENTURY.fullmatch(text):
        century = int(text)
        if century == 0:
            raise ValueError("the century 00 contains the year 0, which is refused")
        return year_interval(100 * century, 100 * century + 99)
    raise ValueError(f"not a reduced date YYYY-MM, YYYY or YY: {text!r}")


@_equation("EQ-MEAS-TIME-061")
@_scientific_method(
    "uncertis.format_reduced_date", operation="measurement.time.reduced_date_text"
)
def format_reduced_date(interval: DayInterval) -> str:
    """Write an interval of days as a date of reduced precision.

    Args:
        interval: A whole calendar month, a whole calendar year or a whole
            century (from 1 January of ``YY00`` to 31 December of ``YY99``).

    Returns:
        ``YYYY-MM``, ``YYYY`` or ``YY``.

    Raises:
        ValueError: If the interval is none of the three.

    References:
        [EQ-MEAS-TIME-061].

    """
    first, last = interval.first, interval.last
    if first.day == 1 and (first.year, first.month) == (last.year, last.month):
        if month_interval(first.year, first.month) == interval:
            return f"{first.year:04d}-{first.month:02d}"
    if first.month == 1 and first.day == 1 and last.month == 12 and last.day == 31:
        if first.year == last.year:
            return f"{first.year:04d}"
        if first.year % 100 == 0 and last.year == first.year + 99:
            return f"{first.year // 100:02d}"
    raise ValueError("the interval is not a whole month, year or century")
