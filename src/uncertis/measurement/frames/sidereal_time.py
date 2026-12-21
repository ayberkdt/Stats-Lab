"""Equation of the equinoxes, apparent and local sidereal time, polar motion.

:mod:`uncertis.measurement.frames.earth_time` provides Greenwich mean sidereal time
(eq. 2.12 of USNO Circular 179). This module adds the rest of section 2.6.2 of
the circular and the polar-motion formulas of section 6.5:

- the fundamental luni-solar arguments ``l``, ``l'``, ``F``, ``D`` and
  ``Omega`` (eq. 5.19) and the mean obliquity of the ecliptic (eq. 5.12)
  [EQ-MEAS-TIME-030];
- the nutation in longitude as the first 30 of the 1365 terms of the IAU 2000A
  series printed at the end of the circular (eqs. 5.15 and 5.16)
  [EQ-MEAS-TIME-031]. Terms 31 to 1365 are not included; a caller who has the
  full series passes the value of ``Delta psi`` itself;
- the equation of the equinoxes with the nine printed complementary terms
  (eq. 2.14), whose trailing "..." stands for terms the circular does not
  print [EQ-MEAS-TIME-032];
- Greenwich apparent sidereal time (eq. 2.13) and local mean and apparent
  sidereal time (eq. 2.15) [EQ-MEAS-TIME-033];
- the longitude corrected for polar motion (eqs. 2.16 and 6.20) and the
  latitude (eq. 6.21) [EQ-MEAS-TIME-034];
- the wobble matrix (eqs. 6.12 to 6.15) and the TIO locator
  ``s' = -47 microarcseconds T`` [EQ-MEAS-TIME-035].

Angles of the series are in arcseconds, those of the polar-motion formulas
in degrees (longitude, latitude) and arcseconds (``xp``, ``yp``), as the
circular prints them; ``T`` is in Julian centuries of TT from J2000.0.

References:
    [REF-KAPLAN-USNO-C179-2005]. Equations [EQ-MEAS-TIME-024],
    [EQ-MEAS-TIME-030], [EQ-MEAS-TIME-031], [EQ-MEAS-TIME-032],
    [EQ-MEAS-TIME-033], [EQ-MEAS-TIME-034], [EQ-MEAS-TIME-035].

"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Final

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis._scimeta import source as _source
from uncertis.core import require_finite_real
from uncertis.measurement.frames.earth_time import (
    Ut1Epoch,
    greenwich_mean_sidereal_time,
)

__all__ = [
    "EQUATION_OF_EQUINOXES_COMPLEMENTARY_TERMS",
    "MEAN_OBLIQUITY_J2000_ARCSEC",
    "NUTATION_LONGITUDE_TERMS_1_TO_30",
    "LunisolarArguments",
    "SiderealTimes",
    "equation_of_equinoxes_arcsec",
    "equation_of_equinoxes_complementary_arcsec",
    "equation_of_equinoxes_seconds",
    "greenwich_apparent_sidereal_time",
    "local_sidereal_time",
    "lunisolar_arguments",
    "mean_obliquity_arcsec",
    "nutation_in_longitude_arcsec",
    "polar_motion_latitude_degrees",
    "polar_motion_longitude_correction_arcsec",
    "polar_motion_longitude_degrees",
    "sidereal_times",
    "tio_locator_arcsec",
    "wobble_matrix",
]

MEAN_OBLIQUITY_J2000_ARCSEC: Final[float] = 84381.406
"""``epsilon_0`` of eq. (5.12) in arcseconds, as printed after the equation."""

_ARCSEC_PER_TURN: Final[float] = 1296000.0
_ARCSEC_TO_RAD: Final[float] = math.pi / 648000.0
_SECONDS_PER_DAY: Final[float] = 86400.0
_TIME_SECONDS_PER_DEGREE: Final[float] = 3600.0 / 15.0
"""The factor ``3600 / 15`` of eq. (2.15): seconds of time per degree."""
_TIO_LOCATOR_RATE_ARCSEC: Final[float] = -47.0e-6
"""``s' = -47 microarcseconds T``, printed on page 64 of the circular."""

_OBLIQUITY_COEFFICIENTS: Final[tuple[float, ...]] = (
    MEAN_OBLIQUITY_J2000_ARCSEC,
    -46.836769,
    -0.0001831,
    0.00200340,
    -0.000000576,
    -0.0000000434,
)
"""Coefficients of ``T^0 .. T^5`` in eq. (5.12), arcseconds."""

_ARGUMENT_COEFFICIENTS: Final[tuple[tuple[float, ...], ...]] = (
    (485868.249036, 1717915923.2178, 31.8792, 0.051635, -0.00024470),
    (1287104.79305, 129596581.0481, -0.5532, 0.000136, -0.00001149),
    (335779.526232, 1739527262.8478, -12.7512, -0.001037, 0.00000417),
    (1072260.70369, 1602961601.2090, -6.3706, 0.006593, -0.00003169),
    (450160.398036, -6962890.5431, 7.4722, 0.007702, -0.00005939),
)
"""Eq. (5.19), rows ``l, l', F, D, Omega``, coefficients of ``T^0 .. T^4``."""

NUTATION_LONGITUDE_TERMS_1_TO_30: Final[
    tuple[tuple[tuple[int, int, int, int, int], float, float, float], ...]
] = (
    ((0, 0, 0, 0, 1), -17.2064161, -0.0174666, 0.0033386),
    ((0, 0, 2, -2, 2), -1.3170906, -0.0001675, -0.0013696),
    ((0, 0, 2, 0, 2), -0.2276413, -0.0000234, 0.0002796),
    ((0, 0, 0, 0, 2), 0.2074554, 0.0000207, -0.0000698),
    ((0, 1, 0, 0, 0), 0.1475877, -0.0003633, 0.0011817),
    ((0, 1, 2, -2, 2), -0.0516821, 0.0001226, -0.0000524),
    ((1, 0, 0, 0, 0), 0.0711159, 0.0000073, -0.0000872),
    ((0, 0, 2, 0, 1), -0.0387298, -0.0000367, 0.0000380),
    ((1, 0, 2, 0, 2), -0.0301461, -0.0000036, 0.0000816),
    ((0, -1, 2, -2, 2), 0.0215829, -0.0000494, 0.0000111),
    ((0, 0, 2, -2, 1), 0.0128227, 0.0000137, 0.0000181),
    ((-1, 0, 2, 0, 2), 0.0123457, 0.0000011, 0.0000019),
    ((-1, 0, 0, 2, 0), 0.0156994, 0.0000010, -0.0000168),
    ((1, 0, 0, 0, 1), 0.0063110, 0.0000063, 0.0000027),
    ((-1, 0, 0, 0, 1), -0.0057976, -0.0000063, -0.0000189),
    ((-1, 0, 2, 2, 2), -0.0059641, -0.0000011, 0.0000149),
    ((1, 0, 2, 0, 1), -0.0051613, -0.0000042, 0.0000129),
    ((-2, 0, 2, 0, 1), 0.0045893, 0.0000050, 0.0000031),
    ((0, 0, 0, 2, 0), 0.0063384, 0.0000011, -0.0000150),
    ((0, 0, 2, 2, 2), -0.0038571, -0.0000001, 0.0000158),
    ((0, -2, 2, -2, 2), 0.0032481, 0.0000000, 0.0000000),
    ((-2, 0, 0, 2, 0), -0.0047722, 0.0000000, -0.0000018),
    ((2, 0, 2, 0, 2), -0.0031046, -0.0000001, 0.0000131),
    ((1, 0, 2, -2, 2), 0.0028593, 0.0000000, -0.0000001),
    ((-1, 0, 2, 0, 1), 0.0020441, 0.0000021, 0.0000010),
    ((2, 0, 0, 0, 0), 0.0029243, 0.0000000, -0.0000074),
    ((0, 0, 2, 0, 0), 0.0025887, 0.0000000, -0.0000066),
    ((0, 1, 0, 0, 1), -0.0014053, -0.0000025, 0.0000079),
    ((-1, 0, 0, 2, 1), 0.0015164, 0.0000010, 0.0000011),
    ((0, 2, 2, -2, 2), -0.0015794, 0.0000072, -0.0000016),
)
"""Terms 1 to 30 of the printed IAU 2000A series (PDF page 102, printed page 88).

Each row is ``((M_l, M_l', M_F, M_D, M_Omega), S, S_dot, C_prime)`` with the
multipliers of ``l, l', F, D, Omega`` (columns 10 to 14 of the circular; columns
1 to 9 are zero for these lunisolar terms) and the coefficients of
``Delta psi`` in arcseconds (``S_dot`` per Julian century).
"""

EQUATION_OF_EQUINOXES_COMPLEMENTARY_TERMS: Final[
    tuple[tuple[float, tuple[int, int, int, int, int], int], ...]
] = (
    (0.00264096, (0, 0, 0, 0, 1), 0),
    (0.00006352, (0, 0, 0, 0, 2), 0),
    (0.00001175, (0, 0, 2, -2, 3), 0),
    (0.00001121, (0, 0, 2, -2, 1), 0),
    (-0.00000455, (0, 0, 2, -2, 2), 0),
    (0.00000202, (0, 0, 2, 0, 3), 0),
    (0.00000198, (0, 0, 2, 0, 1), 0),
    (-0.00000172, (0, 0, 0, 0, 3), 0),
    (-0.00000087, (0, 0, 0, 0, 1), 1),
)
"""Printed complementary terms of eq. (2.14), in arcseconds.

Each row is ``(amplitude, (M_l, M_l', M_F, M_D, M_Omega), k)`` and stands for
``amplitude * T**k * sin(argument)``.
"""


@dataclass(frozen=True)
class LunisolarArguments:
    """The fundamental luni-solar arguments of eq. (5.19) in radians.

    Attributes:
        l: Mean anomaly of the Moon.
        l_prime: Mean anomaly of the Sun.
        f: Mean argument of latitude of the Moon.
        d: Mean elongation of the Moon from the Sun.
        omega: Mean longitude of the Moon's mean ascending node.

    References:
        [EQ-MEAS-TIME-030]. No mathematical equation is evaluated.

    """

    l: float  # noqa: E741 - the circular's symbol
    l_prime: float
    f: float
    d: float
    omega: float

    @_equation("EQ-MEAS-TIME-031")
    @_source("REF-KAPLAN-USNO-C179-2005", where="Eq. 5.16", relation="background")
    def combination(self, multipliers: tuple[int, int, int, int, int]) -> float:
        """Return ``M_l l + M_l' l' + M_F F + M_D D + M_Omega Omega``.

        Args:
            multipliers: Integer multipliers of ``(l, l', F, D, Omega)``.

        Returns:
            The linear combination in radians (eq. 5.16 for the lunisolar
            terms, whose first nine multipliers are zero).

        References:
            [EQ-MEAS-TIME-031], [REF-KAPLAN-USNO-C179-2005] (eq. 5.16).

        """
        m_l, m_lp, m_f, m_d, m_o = multipliers
        return (
            m_l * self.l
            + m_lp * self.l_prime
            + m_f * self.f
            + m_d * self.d
            + m_o * self.omega
        )


@_equation("EQ-MEAS-TIME-030")
def _polynomial(coefficients: tuple[float, ...], t: float) -> float:
    """Evaluate ``c0 + c1 t + c2 t^2 + ...`` by Horner's rule.

    Args:
        coefficients: Coefficients of ``T^0, T^1, ...``.
        t: The argument.

    Returns:
        The polynomial value.

    References:
        [EQ-MEAS-TIME-030]. The evaluation is a polynomial sum.

    """
    value = 0.0
    for coefficient in reversed(coefficients):
        value = value * t + coefficient
    return value


@_equation("EQ-MEAS-TIME-030")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 5.4.2, Eq. (5.19), p. 46",
    review="equation_read",
    relation="background",
    note=(
        "Gives the five luni-solar arguments as polynomials in Julian "
        "centuries, in arcseconds before conversion."
    ),
)
@_scientific_method(
    "uncertis.lunisolar_arguments", operation="measurement.time.fundamental_arguments"
)
def lunisolar_arguments(centuries_tt: float) -> LunisolarArguments:
    """Return ``l, l', F, D, Omega`` of eq. (5.19) in radians.

    Each argument is evaluated in arcseconds, reduced modulo 1296000 and
    converted to radians in ``[0, 2 pi)``.

    Args:
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.

    Returns:
        The five arguments.

    Raises:
        ValueError: If ``centuries_tt`` is not finite.

    References:
        [EQ-MEAS-TIME-030], [REF-KAPLAN-USNO-C179-2005] (eq. 5.19).

    """
    t = require_finite_real(centuries_tt, name="centuries_tt")
    values = [
        (math.fmod(_polynomial(row, t), _ARCSEC_PER_TURN) % _ARCSEC_PER_TURN)
        * _ARCSEC_TO_RAD
        for row in _ARGUMENT_COEFFICIENTS
    ]
    return LunisolarArguments(values[0], values[1], values[2], values[3], values[4])


@_equation("EQ-MEAS-TIME-030")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 5.4.1, Eq. (5.12), p. 44",
    review="equation_read",
    relation="background",
    note=(
        "Gives the precession-based mean obliquity polynomial and the J2000.0 "
        "obliquity constant."
    ),
)
@_scientific_method(
    "uncertis.mean_obliquity_arcsec", operation="measurement.time.mean_obliquity"
)
def mean_obliquity_arcsec(centuries_tt: float) -> float:
    """Return the mean obliquity of the ecliptic in arcseconds, eq. (5.12).

    Args:
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.

    Returns:
        ``84381.406 - 46.836769 T - 0.0001831 T^2 + 0.00200340 T^3
        - 0.000000576 T^4 - 0.0000000434 T^5``.

    Raises:
        ValueError: If ``centuries_tt`` is not finite.

    References:
        [EQ-MEAS-TIME-030], [REF-KAPLAN-USNO-C179-2005] (eq. 5.12).

    """
    t = require_finite_real(centuries_tt, name="centuries_tt")
    return _polynomial(_OBLIQUITY_COEFFICIENTS, t)


@_equation("EQ-MEAS-TIME-031")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 5.4.2, Eqs. (5.15)-(5.16), pp. 45-46; IAU 2000A Terms 1-30, p. 88",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the general nutation series and the table used for the default "
        "truncation to thirty terms."
    ),
)
@_scientific_method(
    "uncertis.nutation_in_longitude_arcsec",
    operation="measurement.time.nutation_in_longitude",
)
def nutation_in_longitude_arcsec(
    centuries_tt: float,
    terms: tuple[tuple[tuple[int, int, int, int, int], float, float, float], ...] = (
        NUTATION_LONGITUDE_TERMS_1_TO_30
    ),
) -> float:
    """Return ``Delta psi`` in arcseconds from the printed series, eq. (5.15).

    ``Delta psi = sum_i ((S_i + S_dot_i T) sin Phi_i + C'_i cos Phi_i)`` with
    ``Phi_i`` from eq. (5.16). With the default ``terms`` only the first 30 of
    the 1365 printed terms are summed; the others are not included.

    Args:
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.
        terms: Rows ``((M_l, M_l', M_F, M_D, M_Omega), S, S_dot, C_prime)``.

    Returns:
        The partial sum in arcseconds.

    Raises:
        ValueError: If ``centuries_tt`` is not finite.

    References:
        [EQ-MEAS-TIME-031], [REF-KAPLAN-USNO-C179-2005] (eqs. 5.15, 5.16).

    """
    t = require_finite_real(centuries_tt, name="centuries_tt")
    arguments = lunisolar_arguments(t)
    parts: list[float] = []
    for multipliers, s, s_dot, c_prime in terms:
        phase = arguments.combination(multipliers)
        parts.append((s + s_dot * t) * math.sin(phase) + c_prime * math.cos(phase))
    return math.fsum(parts)


@_equation("EQ-MEAS-TIME-032")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eq. (2.14), p. 17",
    review="equation_read",
    relation="background",
    note=(
        "Gives the nine printed complementary sine terms, including the last "
        "term proportional to TT centuries."
    ),
)
@_scientific_method(
    "uncertis.equation_of_equinoxes_complementary_arcsec",
    operation="measurement.time.equation_of_equinoxes",
)
def equation_of_equinoxes_complementary_arcsec(
    arguments: LunisolarArguments, centuries_tt: float
) -> float:
    """Return the nine printed sine terms of eq. (2.14) in arcseconds.

    Args:
        arguments: ``l, l', F, D, Omega`` from :func:`lunisolar_arguments`.
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.

    Returns:
        ``0.00264096 sin(Omega) + 0.00006352 sin(2 Omega) + ...
        - 0.00000087 T sin(Omega)``.

    Raises:
        ValueError: If ``centuries_tt`` is not finite.

    References:
        [EQ-MEAS-TIME-032], [REF-KAPLAN-USNO-C179-2005] (eq. 2.14).

    """
    t = require_finite_real(centuries_tt, name="centuries_tt")
    return math.fsum(
        amplitude * t**power * math.sin(arguments.combination(multipliers))
        for amplitude, multipliers, power in EQUATION_OF_EQUINOXES_COMPLEMENTARY_TERMS
    )


@_equation("EQ-MEAS-TIME-032")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eq. (2.14), p. 17",
    review="equation_read",
    relation="background",
    note=(
        "Gives the longitude nutation times cosine of mean obliquity plus the "
        "displayed complementary terms."
    ),
)
@_scientific_method(
    "uncertis.equation_of_equinoxes_arcsec",
    operation="measurement.time.equation_of_equinoxes",
)
def equation_of_equinoxes_arcsec(
    centuries_tt: float,
    *,
    dpsi_arcsec: float | None = None,
    complementary: bool = True,
) -> float:
    """Return the equation of the equinoxes in arcseconds, eq. (2.14).

    ``E = Delta psi cos(epsilon) + complementary terms``, with ``epsilon`` the
    mean obliquity of eq. (5.12). The circular's series ends in "..." for terms
    it does not print; they are not included.

    Args:
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.
        dpsi_arcsec: Nutation in longitude in arcseconds. When ``None`` the
            30-term partial series of :func:`nutation_in_longitude_arcsec`
            is used.
        complementary: Add the printed complementary terms. With ``False``
            the traditional ``Delta psi cos(epsilon)`` is returned, which
            the circular calls superseded (section 5.4.2).

    Returns:
        ``E`` in arcseconds.

    Raises:
        ValueError: If an argument is not finite.

    References:
        [EQ-MEAS-TIME-032], [REF-KAPLAN-USNO-C179-2005] (eq. 2.14).

    """
    t = require_finite_real(centuries_tt, name="centuries_tt")
    if dpsi_arcsec is None:
        dpsi = nutation_in_longitude_arcsec(t)
    else:
        dpsi = require_finite_real(dpsi_arcsec, name="dpsi_arcsec")
    total = dpsi * math.cos(mean_obliquity_arcsec(t) * _ARCSEC_TO_RAD)
    if complementary:
        total += equation_of_equinoxes_complementary_arcsec(lunisolar_arguments(t), t)
    return total


@_equation("EQ-MEAS-TIME-033")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eqs. (2.13)-(2.14), pp. 16-17",
    review="equation_read",
    relation="background",
    note=(
        "Divides the arcsecond equation of the equinoxes by fifteen to obtain "
        "seconds of sidereal time."
    ),
)
@_scientific_method(
    "uncertis.equation_of_equinoxes_seconds",
    operation="measurement.time.equation_of_equinoxes",
)
def equation_of_equinoxes_seconds(
    centuries_tt: float,
    *,
    dpsi_arcsec: float | None = None,
    complementary: bool = True,
) -> float:
    """Return ``E / 15``, the equation of the equinoxes in seconds of time.

    Args:
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.
        dpsi_arcsec: Nutation in longitude in arcseconds, or ``None`` for the
            30-term partial series.
        complementary: Add the printed complementary terms.

    Returns:
        ``E / 15`` in seconds.

    Raises:
        ValueError: If an argument is not finite.

    References:
        [EQ-MEAS-TIME-033], [REF-KAPLAN-USNO-C179-2005] (eq. 2.13).

    """
    return (
        equation_of_equinoxes_arcsec(
            centuries_tt, dpsi_arcsec=dpsi_arcsec, complementary=complementary
        )
        / 15.0
    )


@_equation("EQ-MEAS-TIME-024")
@_equation("EQ-MEAS-TIME-033")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eq. (2.13), p. 16",
    review="equation_read",
    relation="background",
    note=(
        "Adds the equation of the equinoxes expressed in seconds to Greenwich "
        "mean sidereal time."
    ),
)
@_scientific_method(
    "uncertis.greenwich_apparent_sidereal_time",
    operation="measurement.time.sidereal_time",
)
def greenwich_apparent_sidereal_time(
    ut1: Ut1Epoch,
    centuries_tt: float,
    *,
    dpsi_arcsec: float | None = None,
    complementary: bool = True,
    wrap: bool = True,
) -> float:
    """Return Greenwich apparent sidereal time in seconds, eq. (2.13).

    ``GAST = GMST + E / 15``, with GMST from eq. (2.12).

    Args:
        ut1: UT1 instant for the Earth rotation angle.
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.
        dpsi_arcsec: Nutation in longitude in arcseconds, or ``None`` for the
            30-term partial series.
        complementary: Add the printed complementary terms of eq. (2.14).
        wrap: Reduce the result to ``[0, 86400)`` seconds.

    Returns:
        GAST in seconds.

    Raises:
        ValueError: If an argument is not finite.

    References:
        [EQ-MEAS-TIME-033], [EQ-MEAS-TIME-024],
        [REF-KAPLAN-USNO-C179-2005] (eq. 2.13).

    """
    seconds = greenwich_mean_sidereal_time(
        ut1, centuries_tt, wrap=False
    ) + equation_of_equinoxes_seconds(
        centuries_tt, dpsi_arcsec=dpsi_arcsec, complementary=complementary
    )
    if wrap:
        seconds -= _SECONDS_PER_DAY * math.floor(seconds / _SECONDS_PER_DAY)
    return seconds


@_equation("EQ-MEAS-TIME-033")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eq. (2.15), p. 17",
    review="equation_read",
    relation="background",
    note=(
        "Gives the east-positive longitude correction for both local mean and "
        "apparent sidereal times."
    ),
)
@_scientific_method(
    "uncertis.local_sidereal_time", operation="measurement.time.sidereal_time"
)
def local_sidereal_time(
    greenwich_seconds: float, longitude_degrees: float, *, wrap: bool = True
) -> float:
    """Return local sidereal time in seconds, eq. (2.15).

    ``LST = GST + (3600 / 15) lambda`` with ``lambda`` in degrees, positive
    east of Greenwich. Applied to GMST it gives LMST, applied to GAST it gives
    LAST. For LAST the longitude must be the one corrected for polar motion,
    see :func:`polar_motion_longitude_degrees`.

    Args:
        greenwich_seconds: GMST or GAST in seconds.
        longitude_degrees: Longitude of the place in degrees.
        wrap: Reduce the result to ``[0, 86400)`` seconds.

    Returns:
        The local sidereal time in seconds.

    Raises:
        ValueError: If an argument is not finite.

    References:
        [EQ-MEAS-TIME-033], [REF-KAPLAN-USNO-C179-2005] (eq. 2.15).

    """
    seconds = require_finite_real(
        greenwich_seconds, name="greenwich_seconds"
    ) + _TIME_SECONDS_PER_DEGREE * require_finite_real(
        longitude_degrees, name="longitude_degrees"
    )
    if wrap:
        seconds -= _SECONDS_PER_DAY * math.floor(seconds / _SECONDS_PER_DAY)
    return seconds


@_equation("EQ-MEAS-TIME-034")
def _check_geodetic(longitude_degrees: float, latitude_degrees: float) -> None:
    """Validate a geodetic position for the polar-motion formulas.

    Args:
        longitude_degrees: Geodetic longitude in degrees.
        latitude_degrees: Geodetic latitude in degrees.

    Raises:
        ValueError: If a value is not finite or the latitude is not strictly
            between -90 and 90 degrees (the formula has ``tan(latitude)`` and
            the circular says not to use it at polar latitudes).

    References:
        [EQ-MEAS-TIME-034]. No mathematical equation is evaluated.

    """
    require_finite_real(longitude_degrees, name="longitude_degrees")
    lat = require_finite_real(latitude_degrees, name="latitude_degrees")
    if not -90.0 < lat < 90.0:
        raise ValueError("latitude_degrees must lie strictly between -90 and 90")


@_equation("EQ-MEAS-TIME-034")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Eqs. (2.16), (6.20), pp. 17, 65",
    review="equation_read",
    relation="background",
    note=(
        "Gives the first-order longitude increment as the polar-motion "
        "combination times tangent of geodetic latitude."
    ),
)
@_scientific_method(
    "uncertis.polar_motion_longitude_correction_arcsec",
    operation="measurement.frames.polar_motion_correction",
)
def polar_motion_longitude_correction_arcsec(
    longitude_degrees: float,
    latitude_degrees: float,
    xp_arcsec: float,
    yp_arcsec: float,
) -> float:
    """Return ``(xp sin(lambda_G) + yp cos(lambda_G)) tan(phi_G)`` in arcseconds.

    Args:
        longitude_degrees: Geodetic (ITRS) longitude, degrees, east positive.
        latitude_degrees: Geodetic latitude, degrees, strictly inside
            ``(-90, 90)``.
        xp_arcsec: Pole coordinate ``xp`` in arcseconds.
        yp_arcsec: Pole coordinate ``yp`` in arcseconds.

    Returns:
        The correction to the longitude in arcseconds.

    Raises:
        ValueError: If an argument is not finite or the latitude is polar.

    References:
        [EQ-MEAS-TIME-034], [REF-KAPLAN-USNO-C179-2005] (eqs. 2.16, 6.20).

    """
    _check_geodetic(longitude_degrees, latitude_degrees)
    xp = require_finite_real(xp_arcsec, name="xp_arcsec")
    yp = require_finite_real(yp_arcsec, name="yp_arcsec")
    lon = math.radians(longitude_degrees)
    return (xp * math.sin(lon) + yp * math.cos(lon)) * math.tan(
        math.radians(latitude_degrees)
    )


@_equation("EQ-MEAS-TIME-034")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Eqs. (2.16), (6.20), pp. 17, 65",
    review="equation_read",
    relation="background",
    note=(
        "Adds the first-order polar-motion correction to the given longitude in "
        "degrees."
    ),
)
@_scientific_method(
    "uncertis.polar_motion_longitude_degrees",
    operation="measurement.frames.polar_motion_correction",
)
def polar_motion_longitude_degrees(
    longitude_degrees: float,
    latitude_degrees: float,
    xp_arcsec: float,
    yp_arcsec: float,
) -> float:
    """Return the longitude of eq. (2.16) corrected for polar motion, degrees.

    ``lambda = lambda_G + (xp sin(lambda_G) + yp cos(lambda_G)) tan(phi_G) / 3600``.
    The formula is first order in ``xp`` and ``yp`` and is not for polar
    latitudes.

    Args:
        longitude_degrees: Geodetic (ITRS) longitude, degrees, east positive.
        latitude_degrees: Geodetic latitude, degrees, strictly inside
            ``(-90, 90)``.
        xp_arcsec: Pole coordinate ``xp`` in arcseconds.
        yp_arcsec: Pole coordinate ``yp`` in arcseconds.

    Returns:
        ``lambda`` in degrees, to be used in eq. (2.15).

    Raises:
        ValueError: If an argument is not finite or the latitude is polar.

    References:
        [EQ-MEAS-TIME-034], [REF-KAPLAN-USNO-C179-2005] (eqs. 2.16, 6.20).

    """
    return (
        longitude_degrees
        + polar_motion_longitude_correction_arcsec(
            longitude_degrees, latitude_degrees, xp_arcsec, yp_arcsec
        )
        / 3600.0
    )


@_equation("EQ-MEAS-TIME-034")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Eq. (6.21), p. 65",
    review="equation_read",
    relation="background",
    note=(
        "Gives the first-order latitude correction from polar motion with the "
        "arcsecond-to-degree conversion."
    ),
)
@_scientific_method(
    "uncertis.polar_motion_latitude_degrees",
    operation="measurement.frames.polar_motion_correction",
)
def polar_motion_latitude_degrees(
    longitude_degrees: float,
    latitude_degrees: float,
    xp_arcsec: float,
    yp_arcsec: float,
) -> float:
    """Return the latitude of eq. (6.21) corrected for polar motion, degrees.

    ``phi = phi_ITRS + (xp cos(lambda_ITRS) - yp sin(lambda_ITRS)) / 3600``.

    Args:
        longitude_degrees: Geodetic (ITRS) longitude, degrees, east positive.
        latitude_degrees: Geodetic latitude, degrees, strictly inside
            ``(-90, 90)``.
        xp_arcsec: Pole coordinate ``xp`` in arcseconds.
        yp_arcsec: Pole coordinate ``yp`` in arcseconds.

    Returns:
        ``phi`` in degrees.

    Raises:
        ValueError: If an argument is not finite or the latitude is polar.

    References:
        [EQ-MEAS-TIME-034], [REF-KAPLAN-USNO-C179-2005] (eq. 6.21).

    """
    _check_geodetic(longitude_degrees, latitude_degrees)
    xp = require_finite_real(xp_arcsec, name="xp_arcsec")
    yp = require_finite_real(yp_arcsec, name="yp_arcsec")
    lon = math.radians(longitude_degrees)
    return latitude_degrees + (xp * math.cos(lon) - yp * math.sin(lon)) / 3600.0


@_equation("EQ-MEAS-TIME-035")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 6.5.2, p. 64, text before Eq. (6.12)",
    review="equation_read",
    relation="background",
    note=(
        "Gives the linear TIO locator as minus 47 microarcseconds per Julian "
        "century from J2000.0."
    ),
)
@_scientific_method(
    "uncertis.tio_locator_arcsec", operation="measurement.frames.tio_locator"
)
def tio_locator_arcsec(centuries_tt: float) -> float:
    """Return the TIO locator ``s' = -47 microarcseconds T`` in arcseconds.

    Args:
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.

    Returns:
        ``s'`` in arcseconds.

    Raises:
        ValueError: If ``centuries_tt`` is not finite.

    References:
        [EQ-MEAS-TIME-035], [REF-KAPLAN-USNO-C179-2005] (section 6.5.2).

    """
    return _TIO_LOCATOR_RATE_ARCSEC * require_finite_real(
        centuries_tt, name="centuries_tt"
    )


@_equation("EQ-MEAS-TIME-035")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 6.5.2, Eqs. (6.13)-(6.15), p. 64",
    review="equation_read",
    relation="background",
    note=(
        "Gives the rotation product, the expanded matrix and the first-order "
        "polar-motion approximation."
    ),
)
@_scientific_method(
    "uncertis.wobble_matrix", operation="measurement.frames.polar_motion_matrix"
)
def wobble_matrix(
    xp_arcsec: float,
    yp_arcsec: float,
    s_prime_arcsec: float = 0.0,
    *,
    first_order: bool = False,
) -> tuple[tuple[float, float, float], ...]:
    """Return the polar-motion matrix ``W`` of eqs. (6.13) and (6.15).

    The default is the closed form on the left of eq. (6.15), equal to
    ``R3(-s') R2(xp) R1(yp)``; ``first_order=True`` returns the right-hand
    form ``[[1, -s', -xp], [s', 1, yp], [xp, -yp, 1]]`` with the angles in
    radians.

    Args:
        xp_arcsec: Pole coordinate ``xp`` in arcseconds.
        yp_arcsec: Pole coordinate ``yp`` in arcseconds.
        s_prime_arcsec: TIO locator ``s'`` in arcseconds.
        first_order: Return the first-order approximation.

    Returns:
        Three rows of three floats.

    Raises:
        ValueError: If an argument is not finite.

    References:
        [EQ-MEAS-TIME-035], [REF-KAPLAN-USNO-C179-2005] (eqs. 6.13, 6.15).

    """
    x = require_finite_real(xp_arcsec, name="xp_arcsec") * _ARCSEC_TO_RAD
    y = require_finite_real(yp_arcsec, name="yp_arcsec") * _ARCSEC_TO_RAD
    s = require_finite_real(s_prime_arcsec, name="s_prime_arcsec") * _ARCSEC_TO_RAD
    if first_order:
        return ((1.0, -s, -x), (s, 1.0, y), (x, -y, 1.0))
    sx, cx = math.sin(x), math.cos(x)
    sy, cy = math.sin(y), math.cos(y)
    ss, cs = math.sin(-s), math.cos(-s)
    return (
        (cx * cs, sx * sy * cs + cy * ss, -sx * cy * cs + sy * ss),
        (-cx * ss, -sx * sy * ss + cy * cs, sx * cy * ss + sy * cs),
        (sx, -cx * sy, cx * cy),
    )


@dataclass(frozen=True)
class SiderealTimes:
    """Greenwich and local sidereal times of one instant and place.

    Attributes:
        gmst: Greenwich mean sidereal time in seconds, eq. (2.12).
        equation_of_equinoxes: ``E / 15`` in seconds (signed).
        gast: Greenwich apparent sidereal time in seconds, eq. (2.13).
        longitude_degrees: The longitude used in eq. (2.15), corrected for
            polar motion by eq. (2.16).
        lmst: Local mean sidereal time in seconds.
        last: Local apparent sidereal time in seconds.

    References:
        [EQ-MEAS-TIME-033]. No mathematical equation is evaluated.

    """

    gmst: float
    equation_of_equinoxes: float
    gast: float
    longitude_degrees: float
    lmst: float
    last: float


@_equation("EQ-MEAS-TIME-033")
@_equation("EQ-MEAS-TIME-034")
@_source(
    "REF-KAPLAN-USNO-C179-2005",
    where="Section 2.6.2, Eqs. (2.10)-(2.16), pp. 16-17",
    review="locator_checked",
    relation="background",
    note=(
        "Gives the Earth rotation, mean sidereal time, nutation correction, "
        "apparent time and local longitude conversion composed by the function."
    ),
)
@_scientific_method(
    "uncertis.sidereal_times", operation="measurement.time.sidereal_time"
)
def sidereal_times(
    ut1: Ut1Epoch,
    centuries_tt: float,
    longitude_degrees: float,
    latitude_degrees: float,
    *,
    xp_arcsec: float = 0.0,
    yp_arcsec: float = 0.0,
    dpsi_arcsec: float | None = None,
    complementary: bool = True,
) -> SiderealTimes:
    """Return GMST, E, GAST, LMST and LAST for an instant and a place.

    Args:
        ut1: UT1 instant.
        centuries_tt: ``T`` in Julian centuries of TT from J2000.0.
        longitude_degrees: Geodetic longitude, degrees, east positive.
        latitude_degrees: Geodetic latitude, degrees, strictly inside
            ``(-90, 90)``.
        xp_arcsec: Pole coordinate ``xp`` in arcseconds (zero: no correction).
        yp_arcsec: Pole coordinate ``yp`` in arcseconds.
        dpsi_arcsec: Nutation in longitude in arcseconds, or ``None`` for the
            30-term partial series.
        complementary: Add the printed complementary terms of eq. (2.14).

    Returns:
        GMST, GAST, LMST and LAST in seconds, each in ``[0, 86400)``, the
        signed ``E / 15`` and the longitude used.

    Raises:
        ValueError: If an argument is not finite or the latitude is polar.

    References:
        [EQ-MEAS-TIME-033], [EQ-MEAS-TIME-034],
        [REF-KAPLAN-USNO-C179-2005] (eqs. 2.13, 2.15, 2.16).

    """
    longitude = polar_motion_longitude_degrees(
        longitude_degrees, latitude_degrees, xp_arcsec, yp_arcsec
    )
    gmst = greenwich_mean_sidereal_time(ut1, centuries_tt)
    e_seconds = equation_of_equinoxes_seconds(
        centuries_tt, dpsi_arcsec=dpsi_arcsec, complementary=complementary
    )
    gast = greenwich_apparent_sidereal_time(
        ut1, centuries_tt, dpsi_arcsec=dpsi_arcsec, complementary=complementary
    )
    return SiderealTimes(
        gmst=gmst,
        equation_of_equinoxes=e_seconds,
        gast=gast,
        longitude_degrees=longitude,
        lmst=local_sidereal_time(gmst, longitude),
        last=local_sidereal_time(gast, longitude),
    )
