"""TDB, UT1, the Earth rotation angle and Greenwich mean sidereal time.

:mod:`uncertis.measurement.frames.time_frames` converts between the atomic scales and
UTC, and :mod:`uncertis.measurement.frames.leap_seconds` ships the leap-second list.
This module adds the time arguments that the Earth-orientation formulas need:

- ``TDB - TT`` by the truncated series of eq. (2.6) of USNO Circular 179
  (printed page 15, PDF page 29), seven terms, coefficients in seconds
  [EQ-MEAS-TIME-020].
- UT1 from UTC with a caller-supplied table of ``UT1 - UTC``: linear
  interpolation between daily values, refusal outside the table and across a
  leap second, and ``UT1 = TT - dT`` with ``dT = 32.184 + dAT - (UT1-UTC)``
  (eqs. 2.7 to 2.9) [EQ-MEAS-TIME-021].
- The prediction formula for ``UT1 - UTC`` that IERS Bulletin A of
  26 November 2026 prints, which the bulletin states does not reproduce its
  own predictions [EQ-MEAS-TIME-022].
- The Earth rotation angle (eqs. 2.10 and 2.11) and Greenwich mean sidereal
  time (eq. 2.12) [EQ-MEAS-TIME-023], [EQ-MEAS-TIME-024].
- The variance of the interpolated ``UT1 - UTC`` and its first-order
  propagation to the Earth rotation angle, derived here
  [EQ-MEAS-TIME-025], [EQ-MEAS-TIME-026].

UT1 is carried as a split day count (whole days and a fraction since J2000.0)
so that the angle keeps double precision at present dates. The equation of the
equinoxes (eqs. 2.13 and 2.14), apparent sidereal time and local sidereal time
are in :mod:`uncertis.measurement.frames.sidereal_time`.

References:
    [REF-KAPLAN-USNO-C179-2005], [REF-IERS-BULLETIN-A-2026-11-26],
    [REF-IANA-LEAP-SECONDS-LIST]. Equations [EQ-MEAS-TIME-020],
    [EQ-MEAS-TIME-021], [EQ-MEAS-TIME-022], [EQ-MEAS-TIME-023],
    [EQ-MEAS-TIME-024], [EQ-MEAS-TIME-025], [EQ-MEAS-TIME-026].

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.core.timescales import TimeScale, TimeStamp
from uncertis.measurement.frames.leap_seconds import (
    IANA_LEAP_SECOND_TABLE,
    NTP_EPOCH,
    UtcCalendar,
    tai_minus_utc,
    utc_calendar_to_tai,
)
from uncertis.measurement.frames.time_frames import (
    DEFAULT_SCALE_OFFSETS,
    LeapSecondTable,
    ScaleOffsets,
    convert_scale,
)

__all__ = [
    "BULLETIN_A_PREDICTION",
    "EARTH_ROTATION_OFFSET",
    "EARTH_ROTATION_RATE",
    "J2000_JD",
    "TDB_MINUS_TT_TERMS",
    "BulletinAPrediction",
    "EarthTimeChain",
    "Ut1Epoch",
    "Ut1UtcTable",
    "besselian_year",
    "bulletin_a_ut1_minus_utc",
    "delta_t_seconds",
    "earth_angular_velocity",
    "earth_rotation_angle",
    "earth_rotation_angle_uncertainty",
    "earth_rotation_period_seconds",
    "greenwich_mean_sidereal_time",
    "julian_centuries_tt",
    "mjd_of_utc",
    "tdb_minus_tt",
    "tdb_minus_tt_at",
    "ut1_epoch",
    "ut2_minus_ut1",
    "utc_to_earth_time",
]

J2000_JD: Final[float] = 2451545.0
"""Julian date of J2000.0, 2000 January 1, 12h, as printed in eq. (2.10)."""

EARTH_ROTATION_OFFSET: Final[float] = 0.7790572732640
"""Rotations at J2000.0 UT1, the constant of eqs. (2.10) and (2.11)."""

EARTH_ROTATION_RATE: Final[float] = 1.00273781191135448
"""Rotations per UT1 day, the rate coefficient of eq. (2.10)."""

_ERA_RATE_FRACTION: Final[float] = 0.00273781191135448
"""The coefficient of ``DU`` in eq. (2.11), written out, not ``RATE - 1``."""
_SECONDS_PER_DAY: Final[float] = 86400.0
_JD_OF_NTP_EPOCH: Final[float] = 2415020.5
"""Julian date of 1900-01-01T00:00:00, the epoch of the shipped leap table."""
_MJD_ORIGIN: Final[date] = date(1858, 11, 17)
_MJD_OF_J2000_NOON: Final[float] = 51544.5

TDB_MINUS_TT_TERMS: Final[tuple[tuple[float, float, float, int], ...]] = (
    (0.001657, 628.3076, 6.2401, 0),
    (0.000022, 575.3385, 4.2970, 0),
    (0.000014, 1256.6152, 6.1969, 0),
    (0.000005, 606.9777, 4.0212, 0),
    (0.000005, 52.9691, 0.4444, 0),
    (0.000002, 21.3299, 5.5431, 0),
    (0.000010, 628.3076, 4.2490, 1),
)
"""Terms ``(amplitude s, frequency rad/century, phase rad, power of T)`` of (2.6)."""

_GMST_POLYNOMIAL: Final[tuple[float, ...]] = (
    0.014506,
    4612.156534,
    1.3915817,
    -0.00000044,
    -0.000029956,
    -0.0000000368,
)
"""Coefficients of ``T^0 .. T^5`` in arcseconds inside eq. (2.12)."""


@_equation("EQ-MEAS-TIME-021")
@_scientific_method("uncertis.mjd_of_utc", operation="measurement.time.utc_to_mjd")
def mjd_of_utc(calendar: UtcCalendar) -> tuple[int, float]:
    """Return the modified Julian day number and the seconds of the UTC day.

    Args:
        calendar: A UTC reading; the inserted second 60 is refused because it
            has no place in a day of 86400 seconds.

    Returns:
        ``(MJD, seconds)`` with ``MJD`` the integer day number
        (``MJD = JD - 2400000.5``) and ``seconds`` since 00:00:00 UTC.

    Raises:
        ValueError: For the second ``60``.

    References:
        [EQ-MEAS-TIME-021]. The day number is a calendar count.

    """
    if calendar.second == 60:
        raise ValueError(
            "UT1 - UTC is discontinuous across a leap second; no value is "
            "given at 23:59:60"
        )
    mjd = (calendar.day - _MJD_ORIGIN).days
    seconds = (
        calendar.hour * 3600.0
        + calendar.minute * 60.0
        + calendar.second
        + calendar.fraction
    )
    return mjd, seconds


@_equation("EQ-MEAS-TIME-020")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.1, display following Eq. (2.6), p. 15",
    review="equation_read",
    relation="background",
    note=(
        "Defines TT centuries as the TT Julian-date offset from J2000.0 divided "
        "by 36525."
    ),
)
@_scientific_method(
    "uncertis.julian_centuries_tt", operation="measurement.time.julian_centuries"
)
def julian_centuries_tt(tt: TimeStamp) -> float:
    """Return ``T = (JD(TT) - 2451545.0) / 36525`` for a TT timestamp.

    Args:
        tt: A TT timestamp on the epoch of the shipped leap-second table
            (1900-01-01T00:00:00 TT reading).

    Returns:
        Julian centuries of TT from J2000.0.

    Raises:
        ValueError: If the stamp is not TT or has another epoch.

    References:
        [EQ-MEAS-TIME-020]. ``T`` is defined below eq. (2.6) of
        [REF-KAPLAN-USNO-C179-2005].

    """
    if tt.scale != TimeScale.TT or tt.epoch != NTP_EPOCH:
        raise ValueError("a TT stamp on the NTP 1900-01-01 epoch is required")
    days = tt.seconds / _SECONDS_PER_DAY
    return ((_JD_OF_NTP_EPOCH - J2000_JD) + days) / 36525.0


@_equation("EQ-MEAS-TIME-020")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.1, Eq. (2.6), p. 15",
    review="equation_read",
    relation="background",
    note=(
        "Gives the truncated seven-term series with amplitudes in seconds and "
        "angular arguments in radians."
    ),
)
@_scientific_method(
    "uncertis.tdb_minus_tt", operation="measurement.time.tdb_tt_difference"
)
def tdb_minus_tt(centuries: float) -> float:
    """Return ``TDB - TT`` in seconds from the series of eq. (2.6).

    The seven printed terms are summed; the circular states that the
    truncated form has a maximum error of about 10 microseconds from 1600 to
    2200 relative to the longer Fairhead and Bretagnon series, which was not
    read here, so that figure is not checked.

    Args:
        centuries: Julian centuries of TT from J2000.0.

    Returns:
        ``TDB - TT`` in seconds.

    Raises:
        ValueError: If ``centuries`` is not finite.

    References:
        [EQ-MEAS-TIME-020], [REF-KAPLAN-USNO-C179-2005].

    """
    t = require_finite_real(centuries, name="centuries")
    total = 0.0
    for amplitude, frequency, phase, power in TDB_MINUS_TT_TERMS:
        total += amplitude * t**power * math.sin(frequency * t + phase)
    return total


@_equation("EQ-MEAS-TIME-020")
@_scientific_method(
    "uncertis.tdb_minus_tt_at", operation="measurement.time.tdb_minus_tt"
)
def tdb_minus_tt_at(tt: TimeStamp) -> float:
    """Return ``TDB - TT`` in seconds at a TT timestamp.

    Args:
        tt: TT timestamp on the shipped epoch.

    Returns:
        The value of eq. (2.6) at ``T = julian_centuries_tt(tt)``.

    Raises:
        ValueError: If the stamp is not TT on the shipped epoch.

    References:
        [EQ-MEAS-TIME-020].

    """
    return tdb_minus_tt(julian_centuries_tt(tt))


@dataclass(frozen=True)
class Ut1UtcTable:
    """A caller-supplied table of daily ``UT1 - UTC`` values.

    Entry ``k`` is the value in seconds at 00:00:00 UTC of the integer
    modified Julian day ``mjd[k]``. The values are interpolated linearly
    between neighbouring days. The optional ``errors`` are standard
    uncertainties of the values; the bulletin that supplies them does not
    define the word "error" in the text read here, so treating them as
    standard uncertainties is an assumption of the caller.

    Attributes:
        mjd: Strictly increasing integer day numbers.
        values: ``UT1 - UTC`` in seconds at each day.
        errors: Optional non-negative standard uncertainties in seconds.
        label: Free-text name of the source of the rows.
        max_gap_days: Largest gap between neighbouring days across which a
            reading is interpolated; larger gaps are refused.

    Raises:
        ValueError: If the table is empty, ragged, not increasing, has a
            non-finite value, a negative error or a non-positive gap limit.

    References:
        [EQ-MEAS-TIME-021]. No mathematical equation is evaluated.

    """

    mjd: tuple[int, ...]
    values: tuple[float, ...]
    errors: tuple[float, ...] | None = None
    label: str = ""
    max_gap_days: int = 1

    @_equation("EQ-MEAS-TIME-021")
    def __post_init__(self) -> None:
        """Validate the table.

        Raises:
            ValueError: If the table is inconsistent.

        References:
            [EQ-MEAS-TIME-021]. No mathematical equation is evaluated.

        """
        days = tuple(int(d) for d in self.mjd)
        vals = tuple(require_finite_real(v, name="values") for v in self.values)
        if not days or len(days) != len(vals):
            raise ValueError("mjd and values must be non-empty and of equal length")
        if any(int(d) != d for d in self.mjd):
            raise ValueError("mjd entries must be integer day numbers")
        if any(b <= a for a, b in zip(days, days[1:], strict=False)):
            raise ValueError("mjd entries must strictly increase")
        if self.max_gap_days < 1:
            raise ValueError("max_gap_days must be at least 1")
        errs: tuple[float, ...] | None = None
        if self.errors is not None:
            errs = tuple(require_finite_real(e, name="errors") for e in self.errors)
            if len(errs) != len(days) or any(e < 0.0 for e in errs):
                raise ValueError("errors must be non-negative and match the rows")
        object.__setattr__(self, "mjd", days)
        object.__setattr__(self, "values", vals)
        object.__setattr__(self, "errors", errs)

    @_equation("EQ-MEAS-TIME-021")
    def _locate(
        self,
        mjd: int,
        seconds: float,
        leap_table: LeapSecondTable,
    ) -> tuple[int, float]:
        """Return the left row index and the weight of the right row.

        Args:
            mjd: Integer day number of the reading.
            seconds: Seconds since 00:00:00 UTC of that day, below 86400.
            leap_table: Table used to detect a leap second in the interval.

        Returns:
            ``(k, w)`` with the reading between rows ``k`` and ``k + 1`` at
            weight ``w`` on the later row; ``w = 0`` at a row.

        Raises:
            ValueError: If the reading is outside the table, between rows
                further apart than ``max_gap_days`` or across a leap second.

        References:
            [EQ-MEAS-TIME-021].

        """
        if mjd < self.mjd[0] or mjd > self.mjd[-1]:
            raise ValueError("reading is outside the UT1 - UTC table")
        right = 0
        while right < len(self.mjd) and self.mjd[right] <= mjd:
            right += 1
        index = right - 1
        if self.mjd[index] == mjd and seconds == 0.0:
            return index, 0.0
        if index + 1 >= len(self.mjd):
            raise ValueError("reading is after the last row of the UT1 - UTC table")
        lo, hi = self.mjd[index], self.mjd[index + 1]
        if hi - lo > self.max_gap_days:
            raise ValueError(
                f"rows MJD {lo} and {hi} are further apart than "
                f"{self.max_gap_days} day(s)"
            )
        before = tai_minus_utc(_MJD_ORIGIN + timedelta(days=lo), leap_table)
        after = tai_minus_utc(_MJD_ORIGIN + timedelta(days=hi), leap_table)
        if before != after:
            raise ValueError(
                f"a leap second falls between rows MJD {lo} and {hi}; UT1 - UTC "
                "jumps there and is not interpolated across it"
            )
        weight = ((mjd - lo) * _SECONDS_PER_DAY + seconds) / (
            (hi - lo) * _SECONDS_PER_DAY
        )
        return index, weight

    @_equation("EQ-MEAS-TIME-021")
    def ut1_minus_utc(
        self,
        calendar: UtcCalendar,
        leap_table: LeapSecondTable = IANA_LEAP_SECOND_TABLE,
    ) -> float:
        """Return ``UT1 - UTC`` in seconds at a UTC reading.

        Args:
            calendar: UTC reading (not the second 60).
            leap_table: Leap-second table used to detect a step between rows.

        Returns:
            The value of the linear interpolation; at a row's own date and
            time 00:00:00 the stored value itself.

        Raises:
            ValueError: Outside the table, across a leap second, between rows
                further apart than the allowed gap, or at the second 60.

        References:
            [EQ-MEAS-TIME-021].

        """
        mjd, seconds = mjd_of_utc(calendar)
        k, w = self._locate(mjd, seconds, leap_table)
        if w == 0.0:
            return self.values[k]
        return (1.0 - w) * self.values[k] + w * self.values[k + 1]

    @_equation("EQ-MEAS-TIME-025")
    def ut1_minus_utc_uncertainty(
        self,
        calendar: UtcCalendar,
        leap_table: LeapSecondTable = IANA_LEAP_SECOND_TABLE,
        *,
        correlation: float = 0.0,
    ) -> float:
        """Return the standard uncertainty of the interpolated value.

        Args:
            calendar: UTC reading (not the second 60).
            leap_table: Leap-second table used to detect a step.
            correlation: Correlation of the errors of the two neighbouring
                rows in ``[0, 1]``; the bulletin does not state one, so the
                default 0 (independent) is the caller's assumption.

        Returns:
            ``sqrt((1-w)^2 u_k^2 + w^2 u_(k+1)^2 + 2 rho w (1-w) u_k u_(k+1))``.

        Raises:
            ValueError: If the table has no errors, the correlation is outside
                ``[0, 1]``, or the reading is refused as in
                :meth:`ut1_minus_utc`.

        References:
            [EQ-MEAS-TIME-025].

        """
        if self.errors is None:
            raise ValueError("the table carries no errors")
        rho = require_finite_real(correlation, name="correlation")
        if not 0.0 <= rho <= 1.0:
            raise ValueError("correlation must lie in [0, 1]")
        mjd, seconds = mjd_of_utc(calendar)
        k, w = self._locate(mjd, seconds, leap_table)
        if w == 0.0:
            return self.errors[k]
        u0, u1 = self.errors[k], self.errors[k + 1]
        variance = (
            ((1.0 - w) * u0) ** 2 + (w * u1) ** 2 + 2.0 * rho * w * (1.0 - w) * u0 * u1
        )
        return math.sqrt(variance)


@dataclass(frozen=True)
class BulletinAPrediction:
    """Parameters of the ``UT1 - UTC`` prediction formula of Bulletin A.

    The bulletin of 26 November 2026 prints
    ``UT1-UTC = -0.1341 - 0.00052 (MJD - 61377) - (UT2-UT1)`` (line 89 of the
    text file) and says that the formulas "will not reproduce the predictions
    given below, but may be used to extend the predictions beyond the end of
    this table" (lines 84 to 85).

    Attributes:
        constant: The constant ``-0.1341`` s.
        slope: The slope ``-0.00052`` s per day.
        mjd_reference: The reference day ``61377``.

    References:
        [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26]. No mathematical
        equation is evaluated.

    """

    constant: float = -0.1341
    slope: float = -0.00052
    mjd_reference: float = 61377.0


BULLETIN_A_PREDICTION: Final[BulletinAPrediction] = BulletinAPrediction()
"""The printed constants of the Bulletin A formula of 26 November 2026."""


@_equation("EQ-MEAS-TIME-022")
@_source("REF-IERS-BULLETIN-A-2026-11-26", where=None, relation="background")
def besselian_year(mjd: float) -> float:
    """Return the Besselian year of a modified Julian date.

    The conversion ``B = 1900.0 + (JD - 2415020.31352) / 365.242198781`` is the
    conventional definition from general knowledge; it was not read in this
    repository, and the bulletin only says that ``T`` is "the date in
    Besselian years". Only the fractional part matters for ``UT2 - UT1``, and
    another convention shifts the result by less than 1 ms.

    Args:
        mjd: Modified Julian date.

    Returns:
        The Besselian year.

    Raises:
        ValueError: If ``mjd`` is not finite.

    References:
        [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26].

    """
    jd = require_finite_real(mjd, name="mjd") + 2400000.5
    return 1900.0 + (jd - 2415020.31352) / 365.242198781


@_equation("EQ-MEAS-TIME-022")
@_source("REF-IERS-BULLETIN-A-2026-11-26", where=None, relation="background")
@_scientific_method(
    "uncertis.ut2_minus_ut1", operation="measurement.time.ut2_ut1_difference"
)
def ut2_minus_ut1(t_besselian: float) -> float:
    """Return ``UT2 - UT1`` in seconds as printed in Bulletin A.

    ``0.022 sin(2 pi T) - 0.012 cos(2 pi T) - 0.006 sin(4 pi T)
    + 0.007 cos(4 pi T)`` with ``T`` the date in Besselian years.

    Args:
        t_besselian: Date in Besselian years.

    Returns:
        ``UT2 - UT1`` in seconds.

    Raises:
        ValueError: If the argument is not finite.

    References:
        [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26].

    """
    t = require_finite_real(t_besselian, name="t_besselian")
    a = 2.0 * math.pi * t
    return (
        0.022 * math.sin(a)
        - 0.012 * math.cos(a)
        - 0.006 * math.sin(2.0 * a)
        + 0.007 * math.cos(2.0 * a)
    )


@_equation("EQ-MEAS-TIME-022")
@_source("REF-IERS-BULLETIN-A-2026-11-26", where=None, relation="background")
@_scientific_method(
    "uncertis.bulletin_a_ut1_minus_utc",
    operation="measurement.time.ut1_minus_utc_prediction",
)
def bulletin_a_ut1_minus_utc(
    mjd: float, parameters: BulletinAPrediction = BULLETIN_A_PREDICTION
) -> float:
    """Return ``UT1 - UTC`` in seconds from the Bulletin A formula.

    The bulletin states that this formula does not reproduce its printed
    predictions; at the 365 printed prediction rows of 26 November 2026 it
    differs from them by up to 0.035 s, so it is an extension rule beyond the
    table, not a fit to it.

    Args:
        mjd: Modified Julian date (UTC).
        parameters: The constant, the slope and the reference day.

    Returns:
        ``constant + slope (MJD - mjd_reference) - (UT2 - UT1)``.

    Raises:
        ValueError: If ``mjd`` is not finite.

    References:
        [EQ-MEAS-TIME-022], [REF-IERS-BULLETIN-A-2026-11-26].

    """
    day = require_finite_real(mjd, name="mjd")
    return (
        parameters.constant
        + parameters.slope * (day - parameters.mjd_reference)
        - ut2_minus_ut1(besselian_year(day))
    )


@_equation("EQ-MEAS-TIME-021")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eq. (2.9) and following display, p. 16",
    review="equation_read",
    relation="background",
    note=(
        "Gives TT minus UT1 as 32.184 seconds plus TAI minus UTC minus UT1 "
        "minus UTC."
    ),
)
@_scientific_method(
    "uncertis.delta_t_seconds", operation="measurement.time.terrestrial_time_offset"
)
def delta_t_seconds(
    ut1_minus_utc: float,
    tai_minus_utc_seconds: float,
    tt_minus_tai: float = DEFAULT_SCALE_OFFSETS.tt_minus_tai,
) -> float:
    """Return ``dT = TT - UT1 = 32.184 + dAT - (UT1 - UTC)`` in seconds.

    Args:
        ut1_minus_utc: ``UT1 - UTC`` in seconds.
        tai_minus_utc_seconds: ``dAT = TAI - UTC`` in seconds.
        tt_minus_tai: ``TT - TAI`` in seconds, ``32.184`` by definition.

    Returns:
        ``tt_minus_tai + dAT - (UT1 - UTC)``.

    Raises:
        ValueError: If an argument is not finite.

    References:
        [EQ-MEAS-TIME-021], [REF-KAPLAN-USNO-C179-2005] (eq. 2.9).

    """
    return (
        require_finite_real(tt_minus_tai, name="tt_minus_tai")
        + require_finite_real(tai_minus_utc_seconds, name="tai_minus_utc_seconds")
        - require_finite_real(ut1_minus_utc, name="ut1_minus_utc")
    )


@dataclass(frozen=True)
class Ut1Epoch:
    """A UT1 instant as whole days and a fraction since J2000.0 UT1.

    ``DU = JD(UT1) - 2451545.0 = whole + fraction``; keeping the parts apart
    avoids the loss of about 40 microseconds that a single double Julian date
    suffers at present dates.

    Attributes:
        whole: Integer number of days since 2000 January 1, 12h UT1.
        fraction: Fraction of a day in ``[0, 1)``; ``frac(JD(UT1))`` of
            eq. (2.11) equals it because 2451545.0 is an integer.

    Raises:
        ValueError: If ``fraction`` is outside ``[0, 1)``.

    References:
        [EQ-MEAS-TIME-023]. No mathematical equation is evaluated.

    """

    whole: int
    fraction: float

    @_equation("EQ-MEAS-TIME-023")
    def __post_init__(self) -> None:
        """Validate the split.

        Raises:
            ValueError: If the fraction is outside ``[0, 1)``.

        References:
            [EQ-MEAS-TIME-023]. No mathematical equation is evaluated.

        """
        if not 0.0 <= self.fraction < 1.0:
            raise ValueError("fraction must be in [0, 1)")

    @property
    @_equation("EQ-MEAS-TIME-023")
    def days_since_j2000(self) -> float:
        """Return ``DU`` as one float (about 40 microseconds of resolution).

        Returns:
            ``whole + fraction``.

        References:
            [EQ-MEAS-TIME-023]. No mathematical equation is evaluated.

        """
        return self.whole + self.fraction


@_equation("EQ-MEAS-TIME-021")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eqs. (2.7) and (2.10), p. 16",
    review="equation_read",
    relation="background",
    note=(
        "Gives UTC plus the actual UT1 minus UTC offset and the UT1 day offset "
        "from J2000.0."
    ),
)
@_scientific_method("uncertis.ut1_epoch", operation="measurement.time.utc_to_ut1")
def ut1_epoch(calendar: UtcCalendar, ut1_minus_utc: float) -> Ut1Epoch:
    """Return the UT1 instant of a UTC reading and a value of ``UT1 - UTC``.

    Eq. (2.7): ``UT1 = UTC + (UT1 - UTC)``.

    Args:
        calendar: UTC reading (not the second 60).
        ut1_minus_utc: ``UT1 - UTC`` in seconds.

    Returns:
        The split day count since J2000.0 UT1.

    Raises:
        ValueError: At the second 60 or for a non-finite offset.

    References:
        [EQ-MEAS-TIME-021], [REF-KAPLAN-USNO-C179-2005] (eq. 2.7).

    """
    mjd, seconds = mjd_of_utc(calendar)
    offset = require_finite_real(ut1_minus_utc, name="ut1_minus_utc")
    whole = float(mjd) - _MJD_OF_J2000_NOON
    fraction = (seconds + offset) / _SECONDS_PER_DAY
    total = whole + fraction
    base = math.floor(total)
    part = (whole - base) + fraction
    if part >= 1.0:
        base += 1
        part -= 1.0
    return Ut1Epoch(int(base), part)


@_equation("EQ-MEAS-TIME-023")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eqs. (2.10)-(2.11), p. 16",
    review="equation_read",
    relation="background",
    note=(
        "Gives both forms in rotations, including the split using the "
        "fractional UT1 Julian date."
    ),
)
@_scientific_method(
    "uncertis.earth_rotation_angle", operation="measurement.time.earth_rotation"
)
def earth_rotation_angle(ut1: Ut1Epoch, *, form: str = "eq2.11") -> float:
    """Return the Earth rotation angle in rotations, in ``[0, 1)``.

    ``eq2.10``: ``0.7790572732640 + 1.00273781191135448 DU``. ``eq2.11``:
    ``0.7790572732640 + 0.00273781191135448 DU + frac(JD(UT1))``, which the
    circular gives as the numerically more precise equivalent when whole
    rotations are dropped.

    Args:
        ut1: UT1 instant.
        form: ``"eq2.10"`` or ``"eq2.11"``.

    Returns:
        The angle in rotations (units of ``2 pi``), reduced to ``[0, 1)``.

    Raises:
        ValueError: For another ``form``.

    References:
        [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005] (eqs. 2.10, 2.11).

    """
    if form == "eq2.11":
        theta = (
            EARTH_ROTATION_OFFSET
            + math.fmod(_ERA_RATE_FRACTION * ut1.whole, 1.0)
            + _ERA_RATE_FRACTION * ut1.fraction
            + ut1.fraction
        )
    elif form == "eq2.10":
        theta = (
            EARTH_ROTATION_OFFSET
            + math.fmod(EARTH_ROTATION_RATE * ut1.whole, 1.0)
            + EARTH_ROTATION_RATE * ut1.fraction
        )
    else:
        raise ValueError("form must be 'eq2.10' or 'eq2.11'")
    return theta - math.floor(theta)


@_equation("EQ-MEAS-TIME-023")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, text following Eq. (2.10), p. 16",
    review="equation_read",
    relation="background",
    note=(
        "Gives the rotation period in seconds of UT1 implied by the printed "
        "rotation rate."
    ),
)
@_scientific_method(
    "uncertis.earth_rotation_period_seconds",
    operation="measurement.time.earth_rotation",
)
def earth_rotation_period_seconds() -> float:
    """Return the Earth rotation period ``86400 / 1.00273781191135448`` s.

    The circular prints 86164.0989036903511 s of UT1 for it; a double keeps
    about eleven decimals, so the printed digits beyond that are checked with
    exact rational arithmetic in the tests.

    Returns:
        The period in seconds of UT1.

    References:
        [EQ-MEAS-TIME-023], [REF-KAPLAN-USNO-C179-2005].

    """
    return _SECONDS_PER_DAY / EARTH_ROTATION_RATE


@_equation("EQ-MEAS-TIME-023")
@_equation("EQ-MEAS-TIME-026")
@_scientific_method(
    "uncertis.earth_angular_velocity", operation="measurement.time.earth_rotation_rate"
)
def earth_angular_velocity() -> float:
    """Return ``2 pi 1.00273781191135448 / 86400`` rad/s.

    Derived here from the printed rate. The circular prints the nominal mean
    angular velocity as 7.292115e-5 rad/s and calls the rate consistent with
    it; the value computed here is 7.29211514670698e-5, which agrees with the
    printed figure to half a unit of its last printed digit.

    Returns:
        The angular velocity in rad/s.

    References:
        [EQ-MEAS-TIME-023], [EQ-MEAS-TIME-026].

    """
    return 2.0 * math.pi * EARTH_ROTATION_RATE / _SECONDS_PER_DAY


@_equation("EQ-MEAS-TIME-024")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eq. (2.12), p. 16",
    review="equation_read",
    relation="background",
    note=(
        "Gives the Earth rotation term and fifth-degree precession polynomial "
        "in TT or TDB centuries."
    ),
)
@_scientific_method(
    "uncertis.greenwich_mean_sidereal_time", operation="measurement.time.sidereal_time"
)
def greenwich_mean_sidereal_time(
    ut1: Ut1Epoch, centuries_tt: float, *, wrap: bool = True
) -> float:
    """Return Greenwich mean sidereal time in seconds from eq. (2.12).

    ``GMST = 86400 theta + (0.014506 + 4612.156534 T + 1.3915817 T^2
    - 0.00000044 T^3 - 0.000029956 T^4 - 0.0000000368 T^5) / 15`` with
    ``theta`` the Earth rotation angle in rotations (a function of UT1) and
    ``T`` the Julian centuries of TDB (equivalently TT) from J2000.0.

    Args:
        ut1: UT1 instant for ``theta``.
        centuries_tt: ``T`` in centuries of TT from J2000.0.
        wrap: Reduce the result to ``[0, 86400)`` seconds.

    Returns:
        GMST in seconds.

    Raises:
        ValueError: If ``centuries_tt`` is not finite.

    References:
        [EQ-MEAS-TIME-024], [REF-KAPLAN-USNO-C179-2005] (eq. 2.12).

    """
    t = require_finite_real(centuries_tt, name="centuries_tt")
    theta = earth_rotation_angle(ut1)
    polynomial = 0.0
    for coefficient in reversed(_GMST_POLYNOMIAL):
        polynomial = polynomial * t + coefficient
    seconds = _SECONDS_PER_DAY * theta + polynomial / 15.0
    if wrap:
        seconds -= _SECONDS_PER_DAY * math.floor(seconds / _SECONDS_PER_DAY)
    return seconds


@_equation("EQ-MEAS-TIME-026")
@_source(
    "REF-JCGM-100-2008",
    where="Section 5.1.2, Eq. (10)",
    review="equation_read",
    relation="background",
    note=(
        "Supplies conversion of input standard uncertainty through a scalar "
        "sensitivity; Earth-rotation constants are separate."
    ),
)
@_scientific_method(
    "uncertis.earth_rotation_angle_uncertainty",
    operation="measurement.time.earth_rotation",
)
def earth_rotation_angle_uncertainty(u_ut1_minus_utc: float) -> float:
    """Return the standard uncertainty of the angle in radians.

    First order: ``theta`` moves by ``2 pi 1.00273781191135448 / 86400`` rad
    per second of ``UT1`` (the printed rate of eq. 2.10 converted to
    seconds), so ``u(theta) = omega u(UT1 - UTC)``. The relation is exactly
    linear. Derived here.

    Args:
        u_ut1_minus_utc: Standard uncertainty of ``UT1 - UTC`` in seconds.

    Returns:
        ``u(theta)`` in radians.

    Raises:
        ValueError: If the uncertainty is negative or not finite.

    References:
        [EQ-MEAS-TIME-026], [REF-JCGM-100-2008].

    """
    u = require_finite_real(u_ut1_minus_utc, name="u_ut1_minus_utc")
    if u < 0.0:
        raise ValueError("an uncertainty cannot be negative")
    return earth_angular_velocity() * u


@dataclass(frozen=True)
class EarthTimeChain:
    """The chain UTC to TAI, TT and TDB, and UTC to UT1 and the angle.

    Attributes:
        calendar: The UTC reading.
        tai: TAI timestamp on the shipped epoch.
        tt: TT timestamp on the shipped epoch.
        tdb_minus_tt: Eq. (2.6) in seconds.
        tdb_seconds: ``TT + (TDB - TT)`` as seconds since the shipped epoch,
            a plain number because the scale enumeration has no TDB; it
            resolves about half a microsecond at present dates.
        ut1_minus_utc: Interpolated value in seconds.
        u_ut1_minus_utc: Standard uncertainty of that value, or ``None`` when
            the table carries no errors.
        ut1: Split UT1 instant.
        delta_t: ``TT - UT1`` in seconds, eq. (2.9).
        era_rotations: Earth rotation angle in rotations.
        era_radians: The same in radians.
        u_era_radians: First-order standard uncertainty in radians, or
            ``None``.

    References:
        [EQ-MEAS-TIME-026]. No mathematical equation is evaluated.

    """

    calendar: UtcCalendar
    tai: TimeStamp
    tt: TimeStamp
    tdb_minus_tt: float
    tdb_seconds: float
    ut1_minus_utc: float
    u_ut1_minus_utc: float | None
    ut1: Ut1Epoch
    delta_t: float
    era_rotations: float
    era_radians: float
    u_era_radians: float | None


@_equation("EQ-MEAS-TIME-020")
@_equation("EQ-MEAS-TIME-021")
@_equation("EQ-MEAS-TIME-023")
@_equation("EQ-MEAS-TIME-026")
@_scientific_method(
    "uncertis.utc_to_earth_time", operation="measurement.time.earth_time_chain"
)
def utc_to_earth_time(
    calendar: UtcCalendar,
    ut1_table: Ut1UtcTable,
    leap_table: LeapSecondTable = IANA_LEAP_SECOND_TABLE,
    *,
    offsets: ScaleOffsets = DEFAULT_SCALE_OFFSETS,
    correlation: float = 0.0,
) -> EarthTimeChain:
    """Run the chain UTC to TAI, TT, TDB and UT1 and the Earth rotation angle.

    Args:
        calendar: UTC reading (not the second 60, which has no UT1).
        ut1_table: Caller-supplied ``UT1 - UTC`` table.
        leap_table: Leap-second table on the shipped epoch.
        offsets: ``TT - TAI`` offset.
        correlation: Correlation of neighbouring rows' errors, used only when
            the table carries errors.

    Returns:
        All the intermediate quantities and the angle with its first-order
        uncertainty from the interpolated ``UT1 - UTC``.

    Raises:
        ValueError: If the reading is refused by the leap table or the UT1
            table.

    References:
        [EQ-MEAS-TIME-020], [EQ-MEAS-TIME-021], [EQ-MEAS-TIME-023],
        [EQ-MEAS-TIME-026].

    """
    tai = utc_calendar_to_tai(calendar, leap_table)
    tt = convert_scale(tai, TimeScale.TT, offsets=offsets)
    d_tdb = tdb_minus_tt_at(tt)
    x = ut1_table.ut1_minus_utc(calendar, leap_table)
    u_x: float | None = None
    if ut1_table.errors is not None:
        u_x = ut1_table.ut1_minus_utc_uncertainty(
            calendar, leap_table, correlation=correlation
        )
    ut1 = ut1_epoch(calendar, x)
    rotations = earth_rotation_angle(ut1)
    dat = tai.seconds - _utc_ntp_seconds(calendar)
    return EarthTimeChain(
        calendar=calendar,
        tai=tai,
        tt=tt,
        tdb_minus_tt=d_tdb,
        tdb_seconds=tt.seconds + d_tdb,
        ut1_minus_utc=x,
        u_ut1_minus_utc=u_x,
        ut1=ut1,
        delta_t=delta_t_seconds(x, dat, offsets.tt_minus_tai),
        era_rotations=rotations,
        era_radians=2.0 * math.pi * rotations,
        u_era_radians=(None if u_x is None else earth_rotation_angle_uncertainty(u_x)),
    )


@_equation("EQ-MEAS-TIME-021")
def _utc_ntp_seconds(calendar: UtcCalendar) -> float:
    """Return the UTC reading in NTP seconds without an inserted second.

    Args:
        calendar: UTC reading with ``second < 60``.

    Returns:
        Seconds since 1900-01-01T00:00:00.

    References:
        [EQ-MEAS-TIME-021]. The value is a calendar count.

    """
    days = (calendar.day - date(1900, 1, 1)).days
    return (
        days * _SECONDS_PER_DAY
        + calendar.hour * 3600.0
        + calendar.minute * 60.0
        + calendar.second
        + calendar.fraction
    )
