"""Certified bounds of the fuel that holds an unstable periodic orbit.

``orbit_correction_bounds`` gives two quick numbers. This module checks much closer
bounds without trusting the program that proposed them. A proposal is a function
``F(T, x)`` of the clock and the scaled deviation, given by its slope ``q``, which is
piecewise quadratic in both variables. A linear programme can find it;
``benchmarks/station_keeping_certificates.py`` has one. The check needs only that some
polynomials are positive. It uses their Bernstein coefficients, which bound a
polynomial on the whole cell and not only at grid points, and rational arithmetic
without rounding [EQ-AERO-SKCERT-001].

The scaled problem itself comes from ``enclose_scaled_orbit``. It rounds outwards and
accepts intervals for the coefficients of the orbit, so that a certificate can cover
every orbit whose coefficients stay within them.

What a returned number covers.
    The mathematical problem of ``orbit_correction_bounds``: one growing mode,
    Gaussian white errors, corrections of any size and direction at any time. All
    errors of discretisation and rounding are covered, up to one assumption: the
    exponential function and the logarithm of the platform are correct within four
    units in the last place. Errors of the model, of the
    computed orbit and of its Floquet vector are covered only as far as the
    intervals contain them.

Experimental (added in 0.28).

References:
    [EQ-AERO-SKCERT-001], [EQ-AERO-SKBOUND-001].

"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import NamedTuple

from uncertis._scimeta import equation as _equation
from uncertis._scimeta import scientific_method as _scientific_method
from uncertis.engineering.aerospace._shared import real as _real
from uncertis.uq.pbox.intervals import (
    Interval,
    interval_exp,
    interval_log,
    interval_sqrt,
)

__all__ = [
    "ScaledOrbit",
    "certified_fuel_ceiling",
    "certified_fuel_floor",
    "enclose_scaled_orbit",
    "finite_time_fuel_floor",
]

_Pair = tuple[float, float]


class ScaledOrbit(NamedTuple):
    """An orbit on the clock on which every deviation grows at the unit rate.

    Each entry is a lower and an upper end. Without intervals in the input ``drift``
    and ``noise`` are one.

    Attributes:
        widths: Advance of the clock in each cell.
        prices: Velocity change per unit of the scaled deviation if a correction made
            in the cell waits for the best later time.
        drift: Growth rate on the clock in each cell.
        noise: Power of the noise on the clock in each cell.
        period: Period of the orbit in the units of the input.

    """

    widths: tuple[_Pair, ...]
    prices: tuple[_Pair, ...]
    drift: tuple[_Pair, ...]
    noise: tuple[_Pair, ...]
    period: _Pair


_ONE = Interval(1.0, 1.0)
_HALF = Interval(0.5, 0.5)
_TWO = Interval(2.0, 2.0)


@_equation("EQ-AERO-SKCERT-001")
def _interval(value: object, name: str) -> Interval:
    """Return a number or a pair of numbers as an interval.

    References:
        [EQ-AERO-SKCERT-001].

    """
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError(f"{name} must hold numbers or pairs of numbers")
        low, high = (_real(v, name=name) for v in value)
        if low > high:
            raise ValueError(f"the ends of an interval in {name} are out of order")
        return Interval(low, high)
    number = _real(value, name=name)
    return Interval(number, number)


@_equation("EQ-AERO-SKCERT-001")
def _hull(*parts: Interval) -> Interval:
    """Return the smallest interval that contains all parts.

    References:
        [EQ-AERO-SKCERT-001].

    """
    return Interval(min(p.lo for p in parts), max(p.hi for p in parts))


@_equation("EQ-AERO-SKCERT-001")
@_scientific_method(
    "uncertis.enclose_scaled_orbit",
    operation="orbit.station_keeping.enclose_scaled_orbit",
)
def enclose_scaled_orbit(
    durations: Sequence[float],
    growth_rates: Sequence[float | _Pair],
    intensities: Sequence[float | _Pair],
    responses: Sequence[float | _Pair],
    *,
    steps: int = 8,
) -> ScaledOrbit:
    """Return an orbit on the scaled clock with outward rounding.

    The arguments are those of ``orbit_correction_bounds``. A growth rate, an intensity
    or a response may be a pair ``(low, high)``. The result then covers every orbit
    whose coefficients stay between these ends, constant or not. The scale of the
    deviation is that of the orbit with the middle values. A floor then holds for every
    such orbit. A ceiling says that each such orbit has a rule of this kind; to know
    which corrections it has put off, that rule needs the true values.

    Args:
        durations: Duration of each part, positive.
        growth_rates: Growth rate in each part. The growth over the period must be
            positive for all values within the pairs.
        intensities: Intensity of the random walk of the estimate in each part, not
            negative. Where the middle value is zero, the growth rate must be a single
            number and the intensity exactly zero.
        responses: Change of the component per unit of velocity change in each part,
            not negative, with at least one positive lower end.
        steps: Cells in each part.

    Returns:
        Enclosures of the advance of the clock, of the prices and of the coefficients.

    Raises:
        ValueError: If an argument is outside its range or a result is not finite.

    Equation:
        [EQ-AERO-SKCERT-001].

    References:
        [EQ-AERO-SKCERT-001].

    """
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer")
    n = len(durations)
    if n == 0 or not n == len(growth_rates) == len(intensities) == len(responses):
        raise ValueError("the sequences must have the same length, at least one")
    d = [_interval(v, "durations") for v in durations]
    rate = [_interval(v, "growth_rates") for v in growth_rates]
    s = [_interval(v, "intensities") for v in intensities]
    c = [_interval(v, "responses") for v in responses]
    if any(v.lo <= 0.0 or v.lo != v.hi for v in d):
        raise ValueError("durations must be positive numbers")
    if min(v.lo for v in s) < 0.0 or min(v.lo for v in c) < 0.0:
        raise ValueError("intensities and responses must be zero or more")
    if max(v.lo for v in c) == 0.0 or max(v.midpoint for v in s) == 0.0:
        raise ValueError("a response and an intensity must be positive somewhere")
    if any(0.0 < v.hi < 1e-100 or v.hi > 1e100 for v in (*d, *s, *c)):
        raise ValueError("a value is outside the supported range")
    zero = Interval(0.0, 0.0)
    least, growth = zero, zero
    for v, t in zip(rate, d, strict=True):
        least += Interval(v.lo, v.lo) * t
        growth += Interval(v.midpoint, v.midpoint) * t
    if least.lo <= 0.0:
        raise ValueError("the deviation must grow over a period")
    largest = max(
        abs(e) * t.hi for v, t in zip(rate, d, strict=True) for e in (v.lo, v.hi)
    )
    if largest > 300.0 or growth.hi > 300.0:
        raise ValueError("the growth is outside the supported range")
    for v, w in zip(rate, s, strict=True):
        if w.midpoint == 0.0 and (w.hi > 0.0 or v.lo != v.hi):
            raise ValueError(
                "where the intensity is zero the coefficients must be exact numbers"
            )

    # One cell of each part; the cells of a part differ only in the size at their end.
    time = [t / float(steps) for t in d]
    middle = [Interval(v.midpoint, v.midpoint) for v in rate]
    power = [Interval(v.midpoint, v.midpoint) ** 2 for v in s]
    kept = [interval_exp(-(_TWO * m * t)) for m, t in zip(middle, time, strict=True)]
    added = [
        p * (t if m.lo == 0.0 else (_ONE - k) / (_TWO * m))
        for p, t, m, k in zip(power, time, middle, kept, strict=True)
    ]
    order = [i for i in range(n - 1, -1, -1) for _ in range(steps)]
    size = zero
    for i in order:
        size = size * kept[i] + added[i]
    size = size / (_ONE - interval_exp(-(_TWO * growth)))
    # Decay of the effect of a later correction, for the ends of the growth rate.
    steps_in_time = list(zip(rate, time, strict=True))
    slow = [interval_exp(-(Interval(v.lo, v.lo) * t)) for v, t in steps_in_time]
    fast = [interval_exp(-(Interval(v.hi, v.hi) * t)) for v, t in steps_in_time]
    spread = [interval_exp(Interval(v.width, v.width) * t) for v, t in steps_in_time]

    def at_end(reach: Interval, i: int) -> Interval:
        """Return the best effect at the end of a cell; a shrinking deviation waits.

        References:
            [EQ-AERO-SKCERT-001].

        """
        high = max(reach.hi, c[i].hi) if rate[i].lo < 0.0 else reach.hi
        low = max(reach.lo, c[i].lo) if rate[i].hi < 0.0 else reach.lo
        return Interval(low, high)

    reach = zero
    for _ in range(2):
        for i in order:
            after = at_end(reach, i)
            reach = Interval(
                max(c[i].lo, (Interval(after.lo, after.lo) * fast[i]).lo),
                max(c[i].hi, (Interval(after.hi, after.hi) * slow[i]).hi),
            )
    widths, prices, drift, noise = [], [], [], []
    for i in order:
        before = size * kept[i] + added[i]
        far, near = interval_sqrt(_TWO * size), interval_sqrt(_TWO * before)
        after = at_end(reach, i)
        earlier = Interval(
            max((Interval(after.lo, after.lo) * fast[i]).lo, 0.0),
            (Interval(after.hi, after.hi) * slow[i]).hi,
        )
        # Both prices are monotone in the cell for the middle growth rate; ``spread``
        # covers the other rates.
        ends = _hull(near, far)
        low = (
            (Interval(ends.lo, ends.lo) / Interval(c[i].hi, c[i].hi)).lo
            if (c[i].hi > 0.0)
            else math.inf
        )
        high = (
            (Interval(ends.hi, ends.hi) / Interval(c[i].lo, c[i].lo)).hi
            if (c[i].lo > 0.0)
            else math.inf
        )
        if earlier.hi > 0.0:
            a = (near / Interval(earlier.hi, earlier.hi)).lo
            b = (far / Interval(after.hi, after.hi)).lo
            low = min(low, (Interval(min(a, b), min(a, b)) / spread[i]).lo)
        if earlier.lo > 0.0:
            a = (near / Interval(earlier.lo, earlier.lo)).hi
            b = (far / Interval(after.lo, after.lo)).hi
            high = min(high, (Interval(max(a, b), max(a, b)) * spread[i]).hi)
        prices.append((low, high))
        if s[i].midpoint == 0.0:
            widths.append((0.0, 0.0))
            drift.append((1.0, 1.0))
            noise.append((1.0, 1.0))
        else:
            advance = middle[i] * time[i] + _HALF * interval_log(before / size)
            widths.append((max(advance.lo, 0.0), max(advance.hi, 0.0)))
            pace = power[i] / (_TWO * _hull(before, size))
            if rate[i].lo == rate[i].hi and s[i].lo == s[i].hi:
                drift.append((1.0, 1.0))
                noise.append((1.0, 1.0))
            else:
                share = s[i] ** 2 / power[i]
                speed = _ONE + (rate[i] - middle[i]) / pace
                drift.append((speed.lo, speed.hi))
                noise.append((max(share.lo, 0.0), share.hi))
        reach = Interval(max(c[i].lo, earlier.lo), max(c[i].hi, earlier.hi))
        size = before
    if not all(math.isfinite(v) for pair in prices for v in pair):
        raise ValueError("a result is outside the floating-point range")
    period = zero
    for t in d:
        period += t
    return ScaledOrbit(
        widths=tuple(reversed(widths)),
        prices=tuple(reversed(prices)),
        drift=tuple(reversed(drift)),
        noise=tuple(reversed(noise)),
        period=(period.lo, period.hi),
    )


@_equation("EQ-AERO-SKCERT-001")
def _least(pair: tuple[Fraction, Fraction], value: Fraction) -> Fraction:
    """Return the least product of ``value`` and a number within ``pair``.

    References:
        [EQ-AERO-SKCERT-001].

    """
    return pair[0] * value if value >= 0 else pair[1] * value


class _Cell(NamedTuple):
    """One cell of a proposal in exact numbers."""

    slopes: tuple[list[Fraction], ...]
    width: tuple[Fraction, Fraction]
    drift: tuple[Fraction, Fraction]
    noise: tuple[Fraction, Fraction]
    places: list[tuple[Fraction, Fraction]]
    prices: list[tuple[Fraction, Fraction]]


@_equation("EQ-AERO-SKCERT-001")
def _cells(
    orbit: ScaledOrbit, starts: Sequence[int], slopes: Sequence[Sequence[float]]
) -> list[_Cell]:
    """Return the cells of a proposal with the places of the cells of the orbit.

    References:
        [EQ-AERO-SKCERT-001].

    """
    count = len(orbit.widths)
    k = len(starts)
    if (
        k == 0
        or starts[0] != 0
        or any(isinstance(v, bool) or not isinstance(v, int) for v in starts)
    ):
        raise ValueError("starts must hold integers and begin with zero")
    ends = [*starts[1:], count]
    if any(a >= b for a, b in zip(starts, ends, strict=True)):
        raise ValueError("starts must increase and stay below the number of cells")
    if len(slopes) != 2 * k:
        raise ValueError("slopes needs two rows for each cell of the proposal")
    exact = [[Fraction(_real(v, name="slopes")) for v in row] for row in slopes]
    out = []
    for j, (a, b) in enumerate(zip(starts, ends, strict=True)):
        part = [(Fraction(x), Fraction(y)) for x, y in orbit.widths[a:b]]
        low = sum((p[0] for p in part), Fraction(0))
        high = sum((p[1] for p in part), Fraction(0))
        if low <= 0:
            raise ValueError("the clock must advance in each cell of the proposal")
        places = []
        done = [Fraction(0), Fraction(0)]
        for x, y in part:
            first = done[0] / (done[0] + high - done[1])
            done = [done[0] + x, done[1] + y]
            rest = low - done[0]
            places.append((min(first, Fraction(1)), done[1] / (done[1] + rest)))
        out.append(
            _Cell(
                slopes=(exact[2 * j], exact[2 * j + 1], exact[(2 * j + 2) % (2 * k)]),
                width=(low, high),
                drift=(
                    Fraction(min(v[0] for v in orbit.drift[a:b])),
                    Fraction(max(v[1] for v in orbit.drift[a:b])),
                ),
                noise=(
                    Fraction(min(v[0] for v in orbit.noise[a:b])),
                    Fraction(max(v[1] for v in orbit.noise[a:b])),
                ),
                places=places,
                prices=[(Fraction(x), Fraction(y)) for x, y in orbit.prices[a:b]],
            )
        )
    return out


@_equation("EQ-AERO-SKCERT-001")
def _knots(knots: Sequence[float], slopes: Sequence[Sequence[float]]) -> list[Fraction]:
    """Return the checked places at which the pieces of the slope meet.

    References:
        [EQ-AERO-SKCERT-001].

    """
    x = [Fraction(_real(v, name="knots")) for v in knots]
    if len(x) < 2 or x[0] != 0 or any(a >= b for a, b in zip(x, x[1:], strict=False)):
        raise ValueError("knots must increase and begin with zero")
    if any(len(row) != 2 * len(x) - 1 for row in slopes):
        raise ValueError("a row of slopes needs two values per piece and one more")
    if any(row[0] != 0.0 for row in slopes):
        raise ValueError("the slope must vanish at zero")
    return x


@_equation("EQ-AERO-SKCERT-001")
def _values(x: list[Fraction], q: list[Fraction]) -> list[Fraction]:
    """Return the Bernstein coefficients of the integral of a slope, piece by piece.

    References:
        [EQ-AERO-SKCERT-001].

    """
    out, total = [], Fraction(0)
    for i in range(len(x) - 1):
        h = (x[i + 1] - x[i]) / 3
        a, m, b = q[2 * i : 2 * i + 3]
        out += [total, total + h * a, total + h * (a + m), total + h * (a + m + b)]
        total = out[-1]
    return out


@_equation("EQ-AERO-SKCERT-001")
def _gains(
    x: list[Fraction], cell: _Cell, pieces: int, *, sign: int
) -> tuple[Fraction, Fraction]:
    """Return a bound of the gain over the first ``pieces`` pieces and one of its tail.

    The gain is ``n q' / 2 + a x q + dF/dT``. With ``sign`` one the result is a lower
    bound, with minus one it is minus an upper bound. The second value bounds the rise
    of the gain beyond the last knot from below.

    References:
        [EQ-AERO-SKCERT-001].

    """
    first, mid, last = cell.slopes
    value = [_values(x, q) for q in cell.slopes]
    pace = (1 / cell.width[1], 1 / cell.width[0])
    best: Fraction | None = None
    rise: Fraction | None = None
    # Weights of the three rows in the change of a quantity with time, times the width.
    changes = ((-2, 2, 0), (-1, 0, 1), (0, -2, 2))
    for q, weight in zip((first, mid, last), changes, strict=True):
        for i in range(pieces):
            a, m, b = q[2 * i : 2 * i + 3]
            left, right = x[i], x[i + 1]
            u, v = 2 * (m - a) / (right - left), 2 * (b - m) / (right - left)
            bend = (u, (2 * u + v) / 3, (u + 2 * v) / 3, v)
            pull = (
                left * a,
                (2 * left * m + right * a) / 3,
                (left * b + 2 * right * m) / 3,
                right * b,
            )
            for r in range(4):
                change = sum(
                    (w * f[4 * i + r] for w, f in zip(weight, value, strict=True)),
                    Fraction(0),
                )
                gain = (
                    _least(cell.noise, sign * bend[r] / 2)
                    + _least(cell.drift, sign * pull[r])
                    + _least(pace, sign * change)
                )
                best = gain if best is None else min(best, gain)
        end = _least(cell.drift, x[-1] * q[-1]) + _least(
            pace,
            sum((w * f[-1] for w, f in zip(weight, value, strict=True)), Fraction(0)),
        )
        tilt = _least(cell.drift, q[-1]) + _least(
            pace,
            sum(
                (w * f[-1] for w, f in zip(weight, cell.slopes, strict=True)),
                Fraction(0),
            ),
        )
        if pieces == len(x) - 1 and sign > 0:
            best = end if best is None else min(best, end)
            rise = tilt if rise is None else min(rise, tilt)
    zero = Fraction(0)
    return (zero if best is None else best), (zero if rise is None else rise)


@_equation("EQ-AERO-SKCERT-001")
def _on(
    ends: tuple[Fraction, Fraction, Fraction], place: tuple[Fraction, Fraction]
) -> tuple[Fraction, Fraction, Fraction]:
    """Return the Bernstein coefficients of a quadratic on a part of its interval.

    References:
        [EQ-AERO-SKCERT-001].

    """

    def blossom(u: Fraction, v: Fraction) -> Fraction:
        """Return the polar form of the quadratic.

        References:
            [EQ-AERO-SKCERT-001].

        """
        a = ends[0] + u * (ends[1] - ends[0])
        b = ends[1] + u * (ends[2] - ends[1])
        return a + v * (b - a)

    u, v = place
    return blossom(u, u), blossom(u, v), blossom(v, v)


@_equation("EQ-AERO-SKCERT-001")
def _down(value: Fraction) -> float:
    """Return a float that is not above ``value``.

    References:
        [EQ-AERO-SKCERT-001].

    """
    near = float(value)
    return near if Fraction(near) <= value else math.nextafter(near, -math.inf)


@_equation("EQ-AERO-SKCERT-001")
@_scientific_method(
    "uncertis.certified_fuel_floor",
    operation="orbit.station_keeping.certified_fuel_floor",
)
def certified_fuel_floor(
    orbit: ScaledOrbit,
    starts: Sequence[int],
    knots: Sequence[float],
    slopes: Sequence[Sequence[float]],
) -> float:
    """Return a lower bound of the mean velocity change of every rule.

    The proposal ``F(T, x)`` is even in ``x`` with ``F(T, 0) = 0``. Its slope is given
    by Bernstein coefficients: in time over each cell of the proposal, in ``x`` between
    the knots, constant beyond the last knot. If the slope never exceeds the price, a
    correction lowers ``F`` by at most the velocity change it costs, so the mean gain of
    ``F`` without corrections bounds the fuel.

    Args:
        orbit: The scaled orbit.
        starts: First cell of ``orbit`` in each cell of the proposal; the first is zero.
        knots: Places at which the pieces of the slope meet, from zero on.
        slopes: Two rows for each cell of the proposal: the slope at its start and the
            middle Bernstein coefficient in time. The start of the next cell completes
            it. Each row holds the value at the first knot, which is zero, then a
            middle coefficient and the value at the next knot for each piece.

    Returns:
        Velocity change per unit time that no rule can undercut in the long run, if
        its mean deviation grows slower than time. It can be negative if the proposal
        is poor.

    Raises:
        ValueError: If the shapes do not fit, the slope exceeds the price anywhere, or
            the gain falls beyond the last knot.

    Equation:
        [EQ-AERO-SKCERT-001].

    References:
        [EQ-AERO-SKCERT-001].

    """
    x = _knots(knots, slopes)
    total = Fraction(0)
    for cell in _cells(orbit, starts, slopes):
        for turn in (1, -1):
            ends = [max(turn * v for v in q) for q in cell.slopes]
            top = (ends[0], ends[1], ends[2])
            for place, price in zip(cell.places, cell.prices, strict=True):
                if max(_on(top, place)) > price[0]:
                    raise ValueError("the slope of the proposal exceeds the price")
        gain, rise = _gains(x, cell, len(x) - 1, sign=1)
        if rise < 0:
            raise ValueError("the gain of the proposal falls beyond the last knot")
        total += _least(cell.width, gain)
    period = (1 / Fraction(orbit.period[1]), 1 / Fraction(orbit.period[0]))
    return _down(_least(period, total))


@_equation("EQ-AERO-SKCERT-001")
@_scientific_method(
    "uncertis.certified_fuel_ceiling",
    operation="orbit.station_keeping.certified_fuel_ceiling",
)
def certified_fuel_ceiling(
    orbit: ScaledOrbit,
    starts: Sequence[int],
    knots: Sequence[float],
    slopes: Sequence[Sequence[float]],
    band: Sequence[int],
) -> float:
    """Return an upper bound of the mean velocity change of one rule.

    The rule keeps the scaled deviation within a band that is constant in each cell of
    the proposal. It corrects to the edge, and at once if the band shrinks from one
    cell to the next. Each correction then waits for the time of largest effect within
    reach, with the same size.

    Args:
        orbit: The scaled orbit.
        starts: As for ``certified_fuel_floor``.
        knots: As for ``certified_fuel_floor``.
        slopes: As for ``certified_fuel_floor``.
        band: Number of the knot at the edge of the band in each cell of the
            proposal, at least one.

    Returns:
        Velocity change per unit time that the rule does not exceed in the long run.

    Raises:
        ValueError: If the shapes do not fit or the slope is below the price at a place
            where the rule corrects.

    Equation:
        [EQ-AERO-SKCERT-001].

    References:
        [EQ-AERO-SKCERT-001].

    """
    x = _knots(knots, slopes)
    cells = _cells(orbit, starts, slopes)
    if len(band) != len(cells) or any(
        isinstance(v, bool) or not isinstance(v, int) or not 1 <= v < len(x)
        for v in band
    ):
        raise ValueError("band must hold the number of a knot after the first per cell")
    total = Fraction(0)
    for j, cell in enumerate(cells):
        edge, before = 2 * band[j], 2 * band[j - 1]
        side = (cell.slopes[0][edge], cell.slopes[1][edge], cell.slopes[2][edge])
        for place, price in zip(cell.places, cell.prices, strict=True):
            if min(_on(side, place)) < price[1]:
                raise ValueError("the slope is below the price at the edge of the band")
        if before > edge and min(cell.slopes[0][edge : before + 1]) < cell.prices[0][1]:
            raise ValueError("the slope is below the price where the band shrinks")
        loss, _unused = _gains(x, cell, band[j], sign=-1)
        total += _least(cell.width, loss)
    period = (1 / Fraction(orbit.period[1]), 1 / Fraction(orbit.period[0]))
    return -_down(_least(period, total))


@_equation("EQ-AERO-SKCERT-002")
@_scientific_method(
    "uncertis.finite_time_fuel_floor",
    operation="orbit.station_keeping.finite_time_fuel_floor",
)
def finite_time_fuel_floor(
    orbit: ScaledOrbit, floor: float, *, revolutions: int, deviation: float
) -> float:
    """Return the least mean velocity change of a mission of finite length.

    A rule can save fuel by letting the deviation grow before the end. The saving is at
    most the velocity change that would remove the final deviation, so the bound is
    ``floor`` times the duration less the price of ``deviation``. The mission begins
    without a deviation and lasts whole revolutions from the start of the first cell.

    Args:
        orbit: The scaled orbit.
        floor: Result of ``certified_fuel_floor`` for this orbit.
        revolutions: Number of revolutions, at least one.
        deviation: Bound of the mean size of the scaled deviation at the end, zero or
            more. A rule that corrects at once at the edge of a band keeps the deviation
            within it; a rule that lets corrections wait does not.

    Returns:
        Lower bound of the mean total velocity change, zero if the bound is void.

    Raises:
        ValueError: If an argument is outside its range.

    Equation:
        [EQ-AERO-SKCERT-002].

    References:
        [EQ-AERO-SKCERT-002].

    """
    if isinstance(revolutions, bool) or not isinstance(revolutions, int):
        raise ValueError("revolutions must be a positive integer")
    if revolutions < 1:
        raise ValueError("revolutions must be a positive integer")
    rate = Fraction(_real(floor, name="floor"))
    left = Fraction(_real(deviation, name="deviation"))
    if left < 0 or rate < 0:
        raise ValueError("floor and deviation must be zero or more")
    price = Fraction(orbit.prices[0][1])
    return max(
        _down(rate * revolutions * Fraction(orbit.period[0]) - left * price), 0.0
    )
