"""Daylight-saving rules from POSIX time-zone strings.

A POSIX ``TZ`` string ``std offset [dst [offset],start[/time],end[/time]]``
describes a zone by a standard name and offset and, optionally, a
daylight-saving name and offset with the two rules that start and end it. This
module reads such a string and gives, at an instant or for a local reading:

- the UTC offset in force and the abbreviation at an instant, and the
  transitions of a year (:class:`PosixTimeZone`, :class:`Transition`)
  [EQ-MEAS-TIME-073], [EQ-MEAS-TIME-074];
- the conversion from UTC to local time, and from a local civil reading back
  to UTC with the two special cases of a transition flagged: a local time that
  occurs twice (ambiguous, the clock is set back) or not at all (nonexistent,
  the clock is set forward) (:func:`local_to_utc`, :class:`LocalResolution`)
  [EQ-MEAS-TIME-075];
- the three date forms of a rule: ``Mm.w.d`` (weekday ``d`` of week ``w`` of
  month ``m``, week 5 meaning the last), ``Jn`` (day ``n`` of 1 to 365, 29
  February never counted) and ``n`` (zero-based day of the year, 29 February
  counted) (:class:`TransitionRule`) [EQ-MEAS-TIME-073].

The string grammar, the date forms, the default of one hour for the daylight
offset and the default transition time of 02:00:00 local time are classical
rules of the POSIX time-zone string that were not read from the standard here.
The library's own restrictions: a daylight name without rules is refused (the
default rules are implementation defined), offsets are limited to 24 hours,
transition times to plus or minus 167 hours (negative and large times are an
extension that zone data with a transition after midnight needs), a name is
three or more ASCII letters or a quoted name of three or more letters, digits,
``+`` or ``-``. Instants are POSIX seconds (``1970-01-01T00:00:00`` UTC is 0,
every day has 86400 seconds, leap seconds are not counted), so a UTC reading
with the second 60 has no instant here; the leap-second tables of
:mod:`uncertis.measurement.frames.leap_seconds` are not used. The offset in force is
the one of the rule for every year, also before the rule existed: the module
knows no history. The tests compare it with the standard library ``zoneinfo``
for zones whose current rule equals a string over every hour of 2000 to 2030
(or from the year the rule began), and with a day-by-day evaluation of the
rule.

References:
    [EQ-MEAS-TIME-073], [EQ-MEAS-TIME-074], [EQ-MEAS-TIME-075].

"""

from __future__ import annotations

import bisect
import re
from dataclasses import dataclass, field

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.measurement.frames._shared import is_leap as _is_leap

__all__ = [
    "LocalInstant",
    "LocalResolution",
    "PosixTimeZone",
    "Transition",
    "TransitionRule",
    "civil_from_unix_seconds",
    "days_from_civil",
    "local_to_utc",
    "parse_posix_tz",
    "unix_seconds_from_civil",
]

_DAY = 86400
_DEFAULT_RULE_TIME = 7200
_MAX_OFFSET_HOURS = 24
_MAX_RULE_HOURS = 167
_CUMULATIVE_DAYS = (0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334)
_NAME = re.compile(r"<([A-Za-z0-9+-]{3,})>|([A-Za-z]{3,})")
_OFFSET = re.compile(r"([+-]?)(\d{1,2})(?::(\d{2})(?::(\d{2}))?)?")
_TIME = re.compile(r"([+-]?)(\d{1,3})(?::(\d{2})(?::(\d{2}))?)?")
_RULE = re.compile(r"M(\d{1,2})\.(\d)\.(\d)|J(\d{1,3})|(\d{1,3})")


@_equation("EQ-MEAS-TIME-073")
def _month_length(year: int, month: int) -> int:
    """Return the number of days of a month.

    Args:
        year: The year.
        month: The month, 1 to 12.

    Returns:
        28 to 31.

    References:
        [EQ-MEAS-TIME-073].

    """
    if month == 2:
        return 29 if _is_leap(year) else 28
    return 30 if month in (4, 6, 9, 11) else 31


@_equation("EQ-MEAS-TIME-073")
@_scientific_method(
    "uncertis.days_from_civil", operation="measurement.time.civil_day_number"
)
def days_from_civil(year: int, month: int, day: int) -> int:
    """Return the days from 1970-01-01 to a proleptic Gregorian date.

    The construction counts days from a March-based year; it is classical and
    was not read here, and the tests compare it with ``datetime.date`` for
    every day of 1900 to 2100 and a seeded sample of years 1 to 9999.

    Args:
        year: The year.
        month: The month, 1 to 12.
        day: The day of the month, valid for that month.

    Returns:
        The day number, 0 for 1970-01-01.

    Raises:
        ValueError: If the month or the day does not exist.

    References:
        [EQ-MEAS-TIME-073].

    """
    if not 1 <= month <= 12 or not 1 <= day <= _month_length(year, month):
        raise ValueError(f"no such date: {year}-{month}-{day}")
    y = year - (1 if month <= 2 else 0)
    era = y // 400
    yoe = y - era * 400
    mp = (month + 9) % 12
    doy = (153 * mp + 2) // 5 + day - 1
    doe = yoe * 365 + yoe // 4 - yoe // 100 + doy
    return era * 146097 + doe - 719468


@_equation("EQ-MEAS-TIME-073")
def _civil_from_days(days: int) -> tuple[int, int, int]:
    """Return ``(year, month, day)`` of a day number.

    Args:
        days: Days from 1970-01-01.

    Returns:
        The proleptic Gregorian date.

    References:
        [EQ-MEAS-TIME-073].

    """
    z = days + 719468
    era = z // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    day = doy - (153 * mp + 2) // 5 + 1
    month = mp + 3 if mp < 10 else mp - 9
    year = yoe + era * 400 + (1 if month <= 2 else 0)
    return year, month, day


@_equation("EQ-MEAS-TIME-073")
@_scientific_method(
    "uncertis.unix_seconds_from_civil",
    operation="measurement.time.posix_civil_conversion",
)
def unix_seconds_from_civil(
    year: int, month: int, day: int, hour: int = 0, minute: int = 0, second: int = 0
) -> int:
    """Return the POSIX seconds of a civil reading read as if it were UTC.

    Args:
        year: The year.
        month: The month, 1 to 12.
        day: The day of the month.
        hour: Hour, 0 to 23.
        minute: Minute, 0 to 59.
        second: Second, 0 to 59 (the second 60 is not an instant here).

    Returns:
        ``86400 days + 3600 hour + 60 minute + second``.

    Raises:
        ValueError: If a field is out of range.

    References:
        [EQ-MEAS-TIME-073].

    """
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        raise ValueError("time of day out of range (the second 60 is not an instant)")
    return days_from_civil(year, month, day) * _DAY + hour * 3600 + minute * 60 + second


@_equation("EQ-MEAS-TIME-073")
@_scientific_method(
    "uncertis.civil_from_unix_seconds",
    operation="measurement.time.posix_civil_conversion",
)
def civil_from_unix_seconds(seconds: int) -> tuple[int, int, int, int, int, int]:
    """Return the civil fields of POSIX seconds read as UTC.

    Args:
        seconds: Whole POSIX seconds.

    Returns:
        ``(year, month, day, hour, minute, second)``.

    References:
        [EQ-MEAS-TIME-073].

    """
    days, rest = divmod(seconds, _DAY)
    year, month, day = _civil_from_days(days)
    return year, month, day, rest // 3600, rest % 3600 // 60, rest % 60


@dataclass(frozen=True)
class TransitionRule:
    """The date and local time of one transition of a POSIX string.

    Attributes:
        form: ``"M"`` (month, week, weekday), ``"J"`` (day of 1 to 365 without
            29 February) or ``"N"`` (zero-based day with 29 February).
        month: Month 1 to 12 for ``"M"``.
        week: Week 1 to 5 for ``"M"``, 5 meaning the last such weekday.
        weekday: Weekday 0 to 6 for ``"M"``, 0 being Sunday.
        day: Day number for ``"J"`` (1 to 365) and ``"N"`` (0 to 365).
        seconds: Local time of the transition in seconds from midnight, from
            -167 to 167 hours, 7200 by default; for the start the clock reads
            standard time, for the end it reads daylight time.

    Raises:
        ValueError: If a field is out of range or the form is unknown.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """

    form: str
    month: int = 0
    week: int = 0
    weekday: int = 0
    day: int = 0
    seconds: int = _DEFAULT_RULE_TIME

    @_equation("EQ-MEAS-TIME-073")
    def __post_init__(self) -> None:
        """Validate the fields.

        Raises:
            ValueError: If a field is out of range.

        References:
            [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

        """
        if self.form == "M":
            if not (
                1 <= self.month <= 12 and 1 <= self.week <= 5 and 0 <= self.weekday <= 6
            ):
                raise ValueError("rule M needs month 1-12, week 1-5, weekday 0-6")
        elif self.form == "J":
            if not 1 <= self.day <= 365:
                raise ValueError("rule J needs a day of 1 to 365")
        elif self.form == "N":
            if not 0 <= self.day <= 365:
                raise ValueError("rule n needs a day of 0 to 365")
        else:
            raise ValueError("rule form must be 'M', 'J' or 'N'")
        if abs(self.seconds) > _MAX_RULE_HOURS * 3600 + 3599:
            raise ValueError("transition time is limited to 167 hours")

    @_equation("EQ-MEAS-TIME-073")
    def day_number(self, year: int) -> int:
        """Return the day number (from 1970-01-01) of the rule in a year.

        For ``Mm.w.d`` the first occurrence of the weekday in the month is
        ``1 + (d - w1) mod 7`` with ``w1`` the weekday of the first of the
        month, week ``w`` is ``7 (w - 1)`` days later, and a result beyond the
        month is moved back one week (so week 5 is the last occurrence). For
        ``Jn`` the day is ``n - 1`` days after 1 January, plus one in a leap
        year when ``n >= 60``. For ``n`` it is ``n`` days after 1 January
        (day 365 of a common year is 1 January of the next year).

        Args:
            year: The year of the transition.

        Returns:
            The day number of the date.

        References:
            [EQ-MEAS-TIME-073].

        """
        jan1 = days_from_civil(year, 1, 1)
        if self.form == "J":
            extra = 1 if _is_leap(year) and self.day >= 60 else 0
            return jan1 + self.day - 1 + extra
        if self.form == "N":
            return jan1 + self.day
        first = days_from_civil(year, self.month, 1)
        first_weekday = (first + 4) % 7
        day = 1 + (self.weekday - first_weekday) % 7 + 7 * (self.week - 1)
        if day > _month_length(year, self.month):
            day -= 7
        return first + day - 1

    @_equation("EQ-MEAS-TIME-073")
    def text(self) -> str:
        """Return the rule as text, omitting the default time.

        Returns:
            For example ``M3.2.0`` or ``J60/-3:30``.

        References:
            [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

        """
        if self.form == "M":
            base = f"M{self.month}.{self.week}.{self.weekday}"
        elif self.form == "J":
            base = f"J{self.day}"
        else:
            base = str(self.day)
        if self.seconds == _DEFAULT_RULE_TIME:
            return base
        return f"{base}/{_format_hms(self.seconds)}"


@_equation("EQ-MEAS-TIME-073")
def _format_hms(seconds: int) -> str:
    """Return ``[-]h[:mm[:ss]]`` for a number of seconds.

    Args:
        seconds: Whole seconds.

    Returns:
        The shortest text with minutes and seconds only when non-zero.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """
    sign = "-" if seconds < 0 else ""
    mag = abs(seconds)
    hours, rest = divmod(mag, 3600)
    minutes, secs = divmod(rest, 60)
    if secs:
        return f"{sign}{hours}:{minutes:02d}:{secs:02d}"
    if minutes:
        return f"{sign}{hours}:{minutes:02d}"
    return f"{sign}{hours}"


@dataclass(frozen=True)
class Transition:
    """One change of the offset in force.

    Attributes:
        instant: POSIX seconds of the change.
        kind: ``"dst-start"`` or ``"dst-end"``.
        offset_before: UTC offset in seconds (east positive) just before.
        offset_after: UTC offset just after.
        local_before: Local reading just before the change, ``instant +
            offset_before``, in seconds from the epoch read as local.
        local_after: Local reading just after, ``instant + offset_after``.

    References:
        [EQ-MEAS-TIME-074]. No mathematical equation is evaluated.

    """

    instant: int
    kind: str
    offset_before: int
    offset_after: int

    @property
    @_equation("EQ-MEAS-TIME-074")
    def local_before(self) -> int:
        """Return the local reading of the last second before the change.

        Returns:
            ``instant + offset_before``, the reading of the old clock at the
            moment of the change.

        References:
            [EQ-MEAS-TIME-074]. No mathematical equation is evaluated.

        """
        return self.instant + self.offset_before

    @property
    @_equation("EQ-MEAS-TIME-074")
    def local_after(self) -> int:
        """Return the local reading of the first second after the change.

        Returns:
            ``instant + offset_after``.

        References:
            [EQ-MEAS-TIME-074]. No mathematical equation is evaluated.

        """
        return self.instant + self.offset_after

    @property
    @_equation("EQ-MEAS-TIME-074")
    def shift(self) -> int:
        """Return the jump of the local clock in seconds.

        Returns:
            ``offset_after - offset_before``: positive for a gap (nonexistent
            times), negative for an overlap (ambiguous times).

        References:
            [EQ-MEAS-TIME-074]. No mathematical equation is evaluated.

        """
        return self.offset_after - self.offset_before


@dataclass(frozen=True)
class LocalInstant:
    """The local reading at a UTC instant.

    Attributes:
        instant: The POSIX seconds.
        offset: UTC offset in force, seconds east of UTC.
        abbreviation: Standard or daylight name in force.
        is_dst: Whether the daylight rule is in force.
        local_seconds: ``instant + offset`` (civil fields through
            :func:`civil_from_unix_seconds`).
        fold: 1 when the local reading occurred once before (the second
            occurrence of an ambiguous time), otherwise 0.

    References:
        [EQ-MEAS-TIME-075]. No mathematical equation is evaluated.

    """

    instant: int
    offset: int
    abbreviation: str
    is_dst: bool
    local_seconds: int
    fold: int


@dataclass(frozen=True)
class LocalResolution:
    """The UTC instants of a local reading and the way it is special.

    Attributes:
        status: ``"unique"``, ``"ambiguous"`` (two instants) or
            ``"nonexistent"`` (no instant: the clock skips the reading).
        local_seconds: The reading in seconds from the epoch read as local.
        instants: Candidate instants indexed by ``fold``: one for a unique
            reading; two for an ambiguous one, the earlier first; two for a
            nonexistent one, the first read with the offset before the
            transition and the second with the offset after.
        offsets: The UTC offset used for each candidate.
        transition: The transition that causes the special case, ``None`` for a
            unique reading.

    References:
        [EQ-MEAS-TIME-075]. No mathematical equation is evaluated.

    """

    status: str
    local_seconds: int
    instants: tuple[int, ...]
    offsets: tuple[int, ...]
    transition: Transition | None

    @_equation("EQ-MEAS-TIME-075")
    def choose(self, fold: int = 0) -> int:
        """Return the instant for ``fold`` 0 or 1.

        Args:
            fold: 0 for the first occurrence (or the reading before the
                transition for a nonexistent time), 1 for the second.

        Returns:
            The POSIX seconds; a unique reading ignores ``fold``.

        Raises:
            ValueError: If ``fold`` is not 0 or 1.

        References:
            [EQ-MEAS-TIME-075]. No mathematical equation is evaluated.

        """
        if fold not in (0, 1):
            raise ValueError("fold must be 0 or 1")
        return self.instants[min(fold, len(self.instants) - 1)]


@dataclass(frozen=True)
class PosixTimeZone:
    """A zone given by a POSIX ``TZ`` string.

    Attributes:
        std_name: Abbreviation of standard time.
        std_offset: UTC offset of standard time in seconds, east positive
            (the string writes the opposite sign).
        dst_name: Abbreviation of daylight time, ``None`` for no daylight time.
        dst_offset: UTC offset of daylight time in seconds, east positive.
        start: Rule of the start of daylight time, read in standard time.
        end: Rule of the end of daylight time, read in daylight time.

    Raises:
        ValueError: If a name is too short, the offsets are beyond 24 hours, or
            the daylight name, offset and the two rules are not all given or
            all absent.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """

    std_name: str
    std_offset: int
    dst_name: str | None = None
    dst_offset: int | None = None
    start: TransitionRule | None = None
    end: TransitionRule | None = None
    _windows: dict[int, tuple[tuple[int, ...], tuple[Transition, ...]]] = field(
        default_factory=dict, init=False, repr=False, compare=False, hash=False
    )

    @_equation("EQ-MEAS-TIME-073")
    def __post_init__(self) -> None:
        """Validate the names, the offsets and the rules.

        Raises:
            ValueError: If a field is inconsistent.

        References:
            [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

        """
        for name in (self.std_name, self.dst_name):
            if name is not None and not re.fullmatch(r"[A-Za-z0-9+-]{3,}", name):
                raise ValueError(f"invalid zone name {name!r}")
        limit = _MAX_OFFSET_HOURS * 3600 + 3599
        for off in (self.std_offset, self.dst_offset):
            if off is not None and abs(off) > limit:
                raise ValueError("an offset is limited to 24 hours")
        given = (self.dst_name, self.dst_offset, self.start, self.end)
        if any(v is None for v in given) and any(v is not None for v in given):
            raise ValueError("a daylight zone needs a name, an offset and two rules")

    @property
    @_equation("EQ-MEAS-TIME-073")
    def has_dst(self) -> bool:
        """Return whether the zone has daylight time.

        Returns:
            ``True`` when the daylight fields are given.

        References:
            [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

        """
        return self.start is not None

    @_equation("EQ-MEAS-TIME-073")
    def text(self) -> str:
        """Return the canonical ``TZ`` string.

        Returns:
            The string that :func:`parse_posix_tz` reads back to an equal
            zone: names quoted when they are not all letters, a daylight offset
            written only when it is not one hour ahead of standard time.

        References:
            [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

        """
        out = _format_name(self.std_name) + _format_hms(-self.std_offset)
        if (
            self.dst_name is None
            or self.dst_offset is None
            or self.start is None
            or self.end is None
        ):
            return out
        out += _format_name(self.dst_name)
        if self.dst_offset != self.std_offset + 3600:
            out += _format_hms(-self.dst_offset)
        return f"{out},{self.start.text()},{self.end.text()}"

    @_equation("EQ-MEAS-TIME-074")
    def transitions(self, year: int) -> tuple[Transition, ...]:
        """Return the transitions whose rule date falls in a year.

        The start is the rule date plus its time, read in standard time, so
        the instant is that local reading minus the standard offset; the end
        is read in daylight time, so the instant is the local reading minus
        the daylight offset (derived here from the definition of the rule).

        Args:
            year: The year of the rule dates.

        Returns:
            The transitions ordered by instant (empty without daylight time).

        References:
            [EQ-MEAS-TIME-074].

        """
        if self.start is None or self.end is None or self.dst_offset is None:
            return ()
        begin = Transition(
            self.start.day_number(year) * _DAY + self.start.seconds - self.std_offset,
            "dst-start",
            self.std_offset,
            self.dst_offset,
        )
        finish = Transition(
            self.end.day_number(year) * _DAY + self.end.seconds - self.dst_offset,
            "dst-end",
            self.dst_offset,
            self.std_offset,
        )
        return tuple(sorted((begin, finish), key=lambda t: t.instant))

    @_equation("EQ-MEAS-TIME-074")
    def utc_offset(self, instant: float) -> int:
        """Return the UTC offset in force at an instant, in seconds east.

        The transitions of the three years around the instant are merged and
        the last one at or before the instant decides: after a start the
        daylight offset is in force, after an end the standard offset
        [EQ-MEAS-TIME-074]. This covers rules whose start falls after the end
        in the year (the southern hemisphere) and transition times beyond a
        day.

        Args:
            instant: POSIX seconds.

        Returns:
            The offset east of UTC in seconds.

        References:
            [EQ-MEAS-TIME-074].

        """
        return self._state(instant)[0]

    @_equation("EQ-MEAS-TIME-074")
    def is_dst(self, instant: float) -> bool:
        """Return whether daylight time is in force at an instant.

        Args:
            instant: POSIX seconds.

        Returns:
            ``True`` after a start and before the next end.

        References:
            [EQ-MEAS-TIME-074].

        """
        return self._state(instant)[1]

    @_equation("EQ-MEAS-TIME-074")
    def abbreviation(self, instant: float) -> str:
        """Return the zone name in force at an instant.

        Args:
            instant: POSIX seconds.

        Returns:
            The standard or the daylight name.

        References:
            [EQ-MEAS-TIME-074].

        """
        if self._state(instant)[1] and self.dst_name is not None:
            return self.dst_name
        return self.std_name

    @_equation("EQ-MEAS-TIME-074")
    def _state(self, instant: float) -> tuple[int, bool]:
        """Return the offset in force and whether it is the daylight one.

        Args:
            instant: POSIX seconds.

        Returns:
            ``(offset, is_dst)``.

        Raises:
            ValueError: If the instant is not finite.

        References:
            [EQ-MEAS-TIME-074].

        """
        try:
            days = int(instant // _DAY)
        except (OverflowError, ValueError):
            raise ValueError("instant must be finite") from None
        if self.start is None:
            return self.std_offset, False
        year = _civil_from_days(days)[0]
        instants, moments = _window(self, year)
        idx = bisect.bisect_right(instants, instant) - 1
        if idx < 0 or self.dst_offset is None:
            return self.std_offset, False
        if moments[idx].kind == "dst-start":
            return self.dst_offset, True
        return self.std_offset, False

    @_equation("EQ-MEAS-TIME-075")
    def to_local(self, instant: int) -> LocalInstant:
        """Return the local reading at a whole-second instant.

        Args:
            instant: POSIX seconds, an integer.

        Returns:
            The offset, name, local seconds and fold.

        References:
            [EQ-MEAS-TIME-075].

        """
        offset, dst = self._state(instant)
        local = instant + offset
        fold = 0
        moments = _window(self, _civil_from_days(instant // _DAY)[0])[1]
        for moment in moments:
            if (
                moment.shift < 0
                and moment.instant <= instant < moment.instant - moment.shift
            ):
                fold = 1
        name = self.dst_name if dst and self.dst_name is not None else self.std_name
        return LocalInstant(instant, offset, name, dst, local, fold)

    @_equation("EQ-MEAS-TIME-075")
    def resolve(self, local_seconds: int) -> LocalResolution:
        """Return the UTC instants of a local reading.

        With the two offsets of the zone, the candidates ``local - offset``
        are kept when the offset in force at that instant is the one used. Two
        kept candidates make the reading ambiguous, none make it
        nonexistent. The transition that causes the case is the one whose
        gap or overlap contains the reading (derived here).

        Args:
            local_seconds: The reading as seconds from the epoch read as
                local.

        Returns:
            The status, the candidate instants and offsets and the
            transition.

        References:
            [EQ-MEAS-TIME-075].

        """
        offsets = {self.std_offset}
        if self.dst_offset is not None:
            offsets.add(self.dst_offset)
        valid = sorted(
            local_seconds - off
            for off in offsets
            if self._state(local_seconds - off)[0] == off
        )
        year = _civil_from_days(local_seconds // _DAY)[0]
        window = _window(self, year)[1]
        if len(valid) == 1:
            u = valid[0]
            return LocalResolution(
                "unique", local_seconds, (u,), (self._state(u)[0],), None
            )
        for moment in window:
            lo = min(moment.local_before, moment.local_after)
            hi = max(moment.local_before, moment.local_after)
            if lo <= local_seconds < hi and moment.shift != 0:
                before = local_seconds - moment.offset_before
                after = local_seconds - moment.offset_after
                if len(valid) == 2 and moment.shift < 0:
                    return LocalResolution(
                        "ambiguous",
                        local_seconds,
                        (before, after),
                        (moment.offset_before, moment.offset_after),
                        moment,
                    )
                if not valid and moment.shift > 0:
                    return LocalResolution(
                        "nonexistent",
                        local_seconds,
                        (before, after),
                        (moment.offset_before, moment.offset_after),
                        moment,
                    )
        raise ValueError("no transition explains the reading")


@_equation("EQ-MEAS-TIME-073")
def _format_name(name: str) -> str:
    """Return a zone name quoted when it is not all letters.

    Args:
        name: The abbreviation.

    Returns:
        ``name`` or ``<name>``.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """
    return name if name.isalpha() and name.isascii() else f"<{name}>"


@_equation("EQ-MEAS-TIME-074")
def _window(
    zone: PosixTimeZone, year: int
) -> tuple[tuple[int, ...], tuple[Transition, ...]]:
    """Return the sorted transitions of the years around ``year``.

    The result is kept in the zone object, which is immutable apart from this
    cache.

    Args:
        zone: The zone.
        year: The central year.

    Returns:
        The instants and the transitions, ordered by instant.

    References:
        [EQ-MEAS-TIME-074].

    """
    cached = zone._windows.get(year)
    if cached is not None:
        return cached
    moments = tuple(
        sorted(
            (t for y in (year - 1, year, year + 1) for t in zone.transitions(y)),
            key=lambda t: t.instant,
        )
    )
    result = (tuple(t.instant for t in moments), moments)
    zone._windows[year] = result
    return result


@_equation("EQ-MEAS-TIME-073")
def _read_hms(
    text: str, pos: int, pattern: re.Pattern[str], limit: int
) -> tuple[int, int]:
    """Read ``[+-]h[:mm[:ss]]`` at a position.

    Args:
        text: The string.
        pos: Start position.
        pattern: The compiled pattern (hours of one to three digits).
        limit: Largest number of hours.

    Returns:
        The signed seconds and the position after the match.

    Raises:
        ValueError: If there is no match or a field is out of range.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """
    match = pattern.match(text, pos)
    if match is None:
        raise ValueError(f"expected a time at position {pos} of {text!r}")
    sign, hours, minutes, seconds = match.groups()
    h, m, s = int(hours), int(minutes or 0), int(seconds or 0)
    if h > limit or m > 59 or s > 59:
        raise ValueError(f"time out of range in {text!r}")
    value = h * 3600 + m * 60 + s
    return (-value if sign == "-" else value), match.end()


@_equation("EQ-MEAS-TIME-073")
def _read_name(text: str, pos: int) -> tuple[str, int]:
    """Read a zone name at a position.

    Args:
        text: The string.
        pos: Start position.

    Returns:
        The name without quotes and the position after it.

    Raises:
        ValueError: If there is no name.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """
    match = _NAME.match(text, pos)
    if match is None:
        raise ValueError(f"expected a zone name at position {pos} of {text!r}")
    return (match.group(1) or match.group(2)), match.end()


@_equation("EQ-MEAS-TIME-073")
def _read_rule(text: str, pos: int) -> tuple[TransitionRule, int]:
    """Read ``Mm.w.d``, ``Jn`` or ``n`` with an optional ``/time``.

    Args:
        text: The string.
        pos: Start position.

    Returns:
        The rule and the position after it.

    Raises:
        ValueError: If the text is not a rule.

    References:
        [EQ-MEAS-TIME-073]. No mathematical equation is evaluated.

    """
    match = _RULE.match(text, pos)
    if match is None:
        raise ValueError(f"expected a rule at position {pos} of {text!r}")
    month, week, weekday, jday, nday = match.groups()
    pos = match.end()
    seconds = _DEFAULT_RULE_TIME
    if pos < len(text) and text[pos] == "/":
        seconds, pos = _read_hms(text, pos + 1, _TIME, _MAX_RULE_HOURS)
    if month is not None:
        rule = TransitionRule("M", int(month), int(week), int(weekday), 0, seconds)
    elif jday is not None:
        rule = TransitionRule("J", day=int(jday), seconds=seconds)
    else:
        rule = TransitionRule("N", day=int(nday), seconds=seconds)
    return rule, pos


@_equation("EQ-MEAS-TIME-073")
@_scientific_method(
    "uncertis.parse_posix_tz", operation="measurement.time.posix_time_zone"
)
def parse_posix_tz(text: str) -> PosixTimeZone:
    """Read a POSIX ``TZ`` string.

    The grammar is ``std offset [dst [offset],start[/time],end[/time]]``. The
    offset is hours west of UTC (``EST5`` is UTC-5), so the stored east offset
    is its negative; without an offset after ``dst`` it is one hour ahead of
    standard time. A string with a daylight name but no rules is refused.
    A leading colon, spaces and trailing text are refused.

    Args:
        text: The string, for example ``"EST5EDT,M3.2.0,M11.1.0"`` or
            ``"<+0545>-5:45"``.

    Returns:
        The zone.

    Raises:
        ValueError: If the text is not a string of the supported grammar.

    References:
        [EQ-MEAS-TIME-073].

    """
    if not isinstance(text, str) or not text:
        raise ValueError("a TZ string must be non-empty text")
    std_name, pos = _read_name(text, 0)
    west, pos = _read_hms(text, pos, _OFFSET, _MAX_OFFSET_HOURS)
    std_offset = -west
    if pos == len(text):
        return PosixTimeZone(std_name, std_offset)
    dst_name, pos = _read_name(text, pos)
    dst_offset = std_offset + 3600
    if pos < len(text) and text[pos] != ",":
        west, pos = _read_hms(text, pos, _OFFSET, _MAX_OFFSET_HOURS)
        dst_offset = -west
    if pos >= len(text) or text[pos] != ",":
        raise ValueError("a daylight zone needs ',start,end' rules")
    start, pos = _read_rule(text, pos + 1)
    if pos >= len(text) or text[pos] != ",":
        raise ValueError("a daylight zone needs two rules")
    end, pos = _read_rule(text, pos + 1)
    if pos != len(text):
        raise ValueError(f"unexpected text after the rules: {text[pos:]!r}")
    return PosixTimeZone(std_name, std_offset, dst_name, dst_offset, start, end)


@_equation("EQ-MEAS-TIME-075")
@_scientific_method(
    "uncertis.local_to_utc", operation="measurement.time.local_reading_resolution"
)
def local_to_utc(
    zone: PosixTimeZone,
    year: int,
    month: int,
    day: int,
    hour: int = 0,
    minute: int = 0,
    second: int = 0,
) -> LocalResolution:
    """Convert a local civil reading to UTC, flagging the transition cases.

    Args:
        zone: The zone.
        year: Local year.
        month: Local month, 1 to 12.
        day: Local day of the month.
        hour: Local hour, 0 to 23.
        minute: Local minute, 0 to 59.
        second: Local second, 0 to 59.

    Returns:
        The resolution: unique, ambiguous (two instants) or nonexistent (the
        two readings of the skipped time, with the offsets before and after the
        transition, ``instants[fold]``).

    Raises:
        ValueError: If a field is out of range.

    References:
        [EQ-MEAS-TIME-075].

    """
    return zone.resolve(unix_seconds_from_civil(year, month, day, hour, minute, second))
