"""Tests for ordinal and reduced-precision dates and the stepped clock model.

The roadmap fixtures contain no entry for these features (the calendar rules
are classical and the clock model is derived in the library), so no fixture ID
is cited. Oracles, all independent of the library code path:

- the standard library ``datetime`` and ``calendar`` over every day of 1900 to
  2100 (ordinal dates, months, years and centuries, written and read back);
- the generalised least-squares solution recomputed in exact rational
  arithmetic (``fractions.Fraction``) from a dense design with explicit step
  indicators, compared at relative 1e-12;
- the existing :func:`uncertis.measurement.fit_clock_model` when no step is
  given;
- the exact covariance of a discretised integrated random walk for the model
  error of an extrapolation, and a seeded simulation of 3000 refits for the
  coverage of the extrapolation interval, compared within a few Monte Carlo
  standard errors.

References:
    [EQ-MEAS-TIME-060], [EQ-MEAS-TIME-061], [EQ-MEAS-TIME-062],
    [EQ-MEAS-TIME-063].

"""

from __future__ import annotations

import calendar
import math
import random
import unittest
from datetime import date, timedelta
from fractions import Fraction

from uncertis.foundations.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    DayInterval,
    date_from_ordinal_date,
    days_in_year,
    fit_clock_model,
    fit_stepped_clock_model,
    format_ordinal_date,
    format_reduced_date,
    month_interval,
    ordinal_date,
    parse_ordinal_date,
    parse_reduced_date,
    year_interval,
)

FIRST_DAY = date(1900, 1, 1)
LAST_DAY = date(2100, 12, 31)
ALL_DAYS = [
    FIRST_DAY + timedelta(days=i) for i in range((LAST_DAY - FIRST_DAY).days + 1)
]


class OrdinalDatesAgainstDatetime(unittest.TestCase):
    """Ordinal dates equal the standard library on every day of 1900 to 2100."""

    def test_every_day_matches_tm_yday_and_strftime(self) -> None:
        """Year and day come from ``tm_yday``, text from ``strftime('%j')``."""
        self.assertEqual(len(ALL_DAYS), 73414)
        for day in ALL_DAYS:
            o = ordinal_date(day)
            self.assertEqual((o.year, o.day), (day.year, day.timetuple().tm_yday))
            extended = f"{day.year:04d}-{day.strftime('%j')}"
            self.assertEqual(format_ordinal_date(day), extended)
            self.assertEqual(
                format_ordinal_date(day, basic=True), extended.replace("-", "")
            )

    def test_round_trips_and_inverse_construction(self) -> None:
        """Reading either layout and rebuilding from year and day give the day."""
        for day in ALL_DAYS:
            ext = format_ordinal_date(day)
            self.assertEqual(parse_ordinal_date(ext), day)
            self.assertEqual(parse_ordinal_date(ext.replace("-", "")), day)
            o = ordinal_date(day)
            self.assertEqual(date_from_ordinal_date(o.year, o.day), day)

    def test_days_in_year_against_calendar_for_all_years(self) -> None:
        """365 or 366 equals the distance of the two 1 January dates."""
        for year in range(1, 9999):
            self.assertEqual(
                days_in_year(year), (date(year + 1, 1, 1) - date(year, 1, 1)).days
            )
            self.assertEqual(days_in_year(year) == 366, calendar.isleap(year))
        self.assertEqual(days_in_year(9999), 365)

    def test_last_day_of_every_year(self) -> None:
        """Day 365 or 366 is 31 December and one more day is refused."""
        for year in range(1, 10000):
            n = days_in_year(year)
            self.assertEqual(date_from_ordinal_date(year, n), date(year, 12, 31))
            with self.assertRaises(ValueError):
                date_from_ordinal_date(year, n + 1)

    def test_refusals(self) -> None:
        """Layouts and days that do not exist are refused, none guessed."""
        for text in (
            "2023-366",
            "2024-000",
            "2024-367",
            "0000-001",
            "2024-1",
            "202-001",
            "2024-0011",
            "2024001-",
            "2024 001",
            "+2024-001",
            "2024-001 ",
            "２０２４-００１",
            "2024-W01",
            "20240101",
            "2024-01-01",
            "",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_ordinal_date(text)
        self.assertEqual(parse_ordinal_date("2024-366"), date(2024, 12, 31))
        for bad in (0, 366, -1, True):
            with self.assertRaises(ValueError):
                date_from_ordinal_date(2023, bad)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            date_from_ordinal_date(10000, 1)


class ReducedDatesAgainstCalendar(unittest.TestCase):
    """Months, years and centuries equal the intervals of the calendar."""

    def test_every_month_matches_monthrange(self) -> None:
        """First and last day and the day count follow ``calendar.monthrange``."""
        for year in range(1900, 2101):
            for month in range(1, 13):
                _, length = calendar.monthrange(year, month)
                interval = parse_reduced_date(f"{year:04d}-{month:02d}")
                self.assertEqual(interval.first, date(year, month, 1))
                self.assertEqual(interval.last, date(year, month, length))
                self.assertEqual(interval.days, length)
                self.assertEqual(interval, month_interval(year, month))
                self.assertEqual(
                    format_reduced_date(interval), f"{year:04d}-{month:02d}"
                )

    def test_every_year_is_the_sum_of_its_months(self) -> None:
        """A year interval has the days of its twelve months and round trips."""
        for year in range(1900, 2101):
            interval = parse_reduced_date(f"{year:04d}")
            months = sum(calendar.monthrange(year, m)[1] for m in range(1, 13))
            self.assertEqual(interval.days, months)
            self.assertEqual(interval, year_interval(year))
            self.assertEqual(interval.first, date(year, 1, 1))
            self.assertEqual(interval.last, date(year, 12, 31))
            self.assertEqual(format_reduced_date(interval), f"{year:04d}")

    def test_centuries_count_leap_days(self) -> None:
        """The century ``19`` has 36524 days, ``20`` has 36525, ``21`` 36524."""
        counts = {}
        for text, first, last in (
            ("19", 1900, 1999),
            ("20", 2000, 2099),
            ("21", 2100, 2199),
        ):
            interval = parse_reduced_date(text)
            self.assertEqual(interval.first, date(first, 1, 1))
            self.assertEqual(interval.last, date(last, 12, 31))
            by_years = sum(
                366 if calendar.isleap(y) else 365 for y in range(first, last + 1)
            )
            self.assertEqual(interval.days, by_years)
            self.assertEqual(format_reduced_date(interval), text)
            counts[text] = interval.days
        self.assertEqual(counts, {"19": 36524, "20": 36525, "21": 36524})
        self.assertEqual(parse_reduced_date("01").first, date(100, 1, 1))
        self.assertEqual(parse_reduced_date("99").last, date(9999, 12, 31))

    def test_every_day_lies_in_exactly_one_interval_of_each_kind(self) -> None:
        """Month, year and century intervals partition the days of 1900 to 2100."""
        for day in ALL_DAYS[::7]:
            month = parse_reduced_date(f"{day.year:04d}-{day.month:02d}")
            year = parse_reduced_date(f"{day.year:04d}")
            century = parse_reduced_date(f"{day.year // 100:02d}")
            self.assertTrue(month.contains(day))
            self.assertTrue(year.contains(day))
            self.assertTrue(century.contains(day))
            self.assertFalse(month.contains(month.first - timedelta(days=1)))
            self.assertFalse(year.contains(year.last + timedelta(days=1)))
        # whole-range count: the three centuries 19, 20 and 21 cover 36524 +
        # 36525 + 36524 days, which is the distance of their end dates
        total = sum(parse_reduced_date(c).days for c in ("19", "20", "21"))
        self.assertEqual(total, (date(2199, 12, 31) - date(1900, 1, 1)).days + 1)

    def test_refusals(self) -> None:
        """Basic ``YYYYMM``, a month 00 or 13, year 0 and century 00 are refused."""
        for text in (
            "202401",
            "2024-00",
            "2024-13",
            "0000",
            "00",
            "0000-05",
            "2024-1",
            "202",
            "2",
            "20245",
            "2024-01-01",
            "２０２４",
            "+2024",
            "20 ",
            "",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_reduced_date(text)
        with self.assertRaises(ValueError):
            month_interval(2024, 13)
        with self.assertRaises(ValueError):
            year_interval(2024, 2023)
        with self.assertRaises(ValueError):
            DayInterval(date(2024, 2, 2), date(2024, 2, 1))

    def test_formatting_only_whole_months_years_and_centuries(self) -> None:
        """A partial month, two months or a year and a half have no reduced form."""
        for interval in (
            DayInterval(date(2024, 2, 1), date(2024, 2, 28)),
            DayInterval(date(2024, 2, 2), date(2024, 2, 29)),
            DayInterval(date(2024, 1, 1), date(2024, 2, 29)),
            DayInterval(date(2024, 1, 1), date(2025, 6, 30)),
            DayInterval(date(2024, 1, 1), date(2123, 12, 31)),
            DayInterval(date(2024, 3, 5), date(2024, 3, 5)),
        ):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                format_reduced_date(interval)
        self.assertEqual(
            format_reduced_date(DayInterval(date(2024, 2, 1), date(2024, 2, 29))),
            "2024-02",
        )
        self.assertEqual(
            format_reduced_date(DayInterval(date(2023, 12, 1), date(2023, 12, 31))),
            "2023-12",
        )


# ---------------------------------------------------------------------------
# stepped clock model
# ---------------------------------------------------------------------------

REL = "logger run 7"
READINGS = (
    0.0,
    6000.0,
    14000.0,
    22000.0,
    29000.0,
    31000.0,
    38000.0,
    46000.0,
    55000.0,
    63000.0,
    64500.0,
    72000.0,
    80000.0,
    86400.0,
)
STEPS = (30000.0, 63500.0)
R0 = 43200.0
OFFSETS = (0.35, 0.80, 0.52)
RATE = 3.0e-6
DRIFT = 2.0e-10
NOISE = (
    0.0011,
    -0.0007,
    0.0004,
    -0.0012,
    0.0009,
    0.0002,
    -0.0005,
    0.0008,
    -0.0010,
    0.0003,
    0.0006,
    -0.0004,
    0.0012,
    -0.0009,
)
SDS = (
    0.0010,
    0.0012,
    0.0008,
    0.0010,
    0.0015,
    0.0009,
    0.0011,
    0.0010,
    0.0013,
    0.0009,
    0.0010,
    0.0012,
    0.0008,
    0.0011,
)


def segment_of(reading: float, steps: tuple[float, ...]) -> int:
    """Return the number of step epochs not after the reading.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    return sum(1 for s in steps if s <= reading)


def true_difference(r: float, steps: tuple[float, ...] = STEPS) -> float:
    """Return ``a_k + rho x + c x^2 / 2`` at a reading.

    References:
        [EQ-MEAS-TIME-062].

    """
    x = r - R0
    return OFFSETS[segment_of(r, steps)] + RATE * x + 0.5 * DRIFT * x * x


def absolute_of(readings: tuple[float, ...], noise: tuple[float, ...]) -> list[float]:
    """Return the absolute times ``r + y(r) + noise``.

    References:
        [EQ-MEAS-TIME-062].

    """
    return [r + true_difference(r) + e for r, e in zip(readings, noise, strict=True)]


def dense_covariance() -> list[list[float]]:
    """Return a non-diagonal SPD covariance ``D + 0.5e-6 1 1' + 3e-7 v v'``.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    v = (1.0, -1.0, 0.5, 0.0, 2.0, -0.5, 1.0, 0.25, -1.5, 1.0, 0.0, -2.0, 0.5, 1.0)
    n = len(v)
    return [
        [
            (SDS[i] ** 2 if i == j else 0.0) + 0.5e-6 + 3e-7 * v[i] * v[j]
            for j in range(n)
        ]
        for i in range(n)
    ]


def diag(values: tuple[float, ...]) -> list[list[float]]:
    """Return the diagonal covariance of squared standard deviations.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    n = len(values)
    return [[values[i] ** 2 if i == j else 0.0 for j in range(n)] for i in range(n)]


def exact_inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the inverse by Gauss-Jordan elimination in exact arithmetic.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    n = len(matrix)
    a = [
        row[:] + [Fraction(int(i == j)) for j in range(n)]
        for i, row in enumerate(matrix)
    ]
    for col in range(n):
        piv = next(r for r in range(col, n) if a[r][col] != 0)
        a[col], a[piv] = a[piv], a[col]
        scale = a[col][col]
        a[col] = [v / scale for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [x - f * y for x, y in zip(a[r], a[col], strict=True)]
    return [row[n:] for row in a]


def mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the matrix product ``a b``.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


def exact_stepped_gls(
    readings: tuple[float, ...],
    absolute: list[float],
    sigma: list[list[float]],
    steps: tuple[float, ...],
    reference: float,
    degree: int,
) -> tuple[list[Fraction], list[list[Fraction]], Fraction]:
    """Return ``(theta, covariance, chi2)`` of the stepped GLS in exact arithmetic.

    The design has one indicator column per segment (built here from the step
    epochs), then ``x`` and ``x^2 / 2``; the normal equations are solved with
    ``Fraction`` from the exact values of the float inputs.

    References:
        [EQ-MEAS-TIME-062].

    """
    n = len(readings)
    k = len(steps) + 1
    p = k + degree
    x = [Fraction(r) - Fraction(reference) for r in readings]
    y = [Fraction(t) - Fraction(r) for t, r in zip(absolute, readings, strict=True)]
    design = [
        [Fraction(int(segment_of(r, steps) == j)) for j in range(k)]
        + [xi, xi * xi / 2][:degree]
        for r, xi in zip(readings, x, strict=True)
    ]
    w = exact_inverse([[Fraction(v) for v in row] for row in sigma])
    at = [[design[i][j] for i in range(n)] for j in range(p)]
    normal = mul(mul(at, w), design)
    cov = exact_inverse(normal)
    rhs = mul(mul(at, w), [[v] for v in y])
    theta = [sum(cov[i][j] * rhs[j][0] for j in range(p)) for i in range(p)]
    resid = [[y[i] - sum(design[i][j] * theta[j] for j in range(p))] for i in range(n)]
    wres = mul(w, resid)
    chi2 = sum(resid[i][0] * wres[i][0] for i in range(n))
    return theta, cov, chi2


def close(test: unittest.TestCase, actual: float, expected: Fraction | float) -> None:
    """Assert equality at relative 1e-12 of the larger magnitude.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    exp = float(expected)
    test.assertLessEqual(
        abs(actual - exp), 1e-12 * max(abs(exp), 1e-300), msg=f"{actual} vs {exp}"
    )


def relative(seconds: float) -> TimeStamp:
    """Return a relative-clock stamp of the test run.

    References:
        [EQ-MEAS-TIME-062]. No mathematical equation is evaluated.

    """
    return TimeStamp(seconds, TimeScale.RELATIVE, REL)


class SteppedFitAgainstExactGls(unittest.TestCase):
    """The fit equals the exact rational GLS solution with explicit indicators."""

    def check(self, degree: int, sigma: list[list[float]], dense: bool) -> None:
        """Compare parameters, covariance and chi-squared with the exact route."""
        absolute = absolute_of(READINGS, NOISE)
        model = fit_stepped_clock_model(
            READINGS,
            absolute,
            STEPS,
            None if dense else SDS,
            covariance=sigma if dense else None,
            degree=degree,
            reference_reading=R0,
            relative_epoch=REL,
        )
        theta, cov, chi2 = exact_stepped_gls(
            READINGS, absolute, sigma, STEPS, R0, degree
        )
        p = 3 + degree
        self.assertEqual(len(model.parameters), p)
        self.assertEqual(model.degrees_of_freedom, 14 - p)
        for i in range(p):
            close(self, model.parameters[i], theta[i])
            for j in range(p):
                close(self, model.covariance[i][j], cov[i][j])
        close(self, model.chi_squared, chi2)

    def test_weighted_quadratic_equals_exact(self) -> None:
        """Three offsets, rate and drift with diagonal weights at 1e-12."""
        self.check(2, diag(SDS), dense=False)

    def test_weighted_line_equals_exact(self) -> None:
        """Three offsets and rate (degree 1) with diagonal weights at 1e-12."""
        self.check(1, diag(SDS), dense=False)

    def test_generalised_quadratic_equals_exact(self) -> None:
        """A dense non-diagonal covariance at 1e-12."""
        self.check(2, dense_covariance(), dense=True)

    def test_generalised_line_equals_exact(self) -> None:
        """A dense non-diagonal covariance, degree 1, at 1e-12."""
        self.check(1, dense_covariance(), dense=True)

    def test_order_of_comparisons_does_not_matter(self) -> None:
        """A permutation of the comparisons leaves the fit unchanged (1e-10)."""
        absolute = absolute_of(READINGS, NOISE)
        a = fit_stepped_clock_model(
            READINGS, absolute, STEPS, SDS, reference_reading=R0
        )
        order = list(range(14))
        random.Random(11).shuffle(order)
        b = fit_stepped_clock_model(
            [READINGS[i] for i in order],
            [absolute[i] for i in order],
            STEPS,
            [SDS[i] for i in order],
            reference_reading=R0,
        )
        for u, v in zip(a.parameters, b.parameters, strict=True):
            self.assertLessEqual(abs(u - v), 1e-10 * max(abs(u), 1e-3))

    def test_noiseless_data_recovers_the_parameters(self) -> None:
        """Exact data give the offsets, rate and drift and the two step sizes."""
        absolute = absolute_of(READINGS, (0.0,) * 14)
        model = fit_stepped_clock_model(
            READINGS, absolute, STEPS, SDS, reference_reading=R0
        )
        for got, want in zip(model.parameters, (*OFFSETS, RATE, DRIFT), strict=True):
            self.assertLessEqual(abs(got - want), 1e-9 * max(abs(want), 1e-3))
        self.assertLessEqual(model.chi_squared, 1e-9)
        size1, _ = model.step_size(1)
        size2, _ = model.step_size(2)
        self.assertLessEqual(abs(size1 - (OFFSETS[1] - OFFSETS[0])), 1e-9)
        self.assertLessEqual(abs(size2 - (OFFSETS[2] - OFFSETS[1])), 1e-9)

    def test_step_size_uncertainty_is_the_exact_difference_variance(self) -> None:
        """``u^2(a_k - a_(k-1)) = C_kk + C_(k-1)(k-1) - 2 C_k(k-1)`` exactly."""
        absolute = absolute_of(READINGS, NOISE)
        sigma = dense_covariance()
        model = fit_stepped_clock_model(
            READINGS, absolute, STEPS, covariance=sigma, reference_reading=R0
        )
        theta, cov, _ = exact_stepped_gls(READINGS, absolute, sigma, STEPS, R0, 2)
        for k in (1, 2):
            value, sd = model.step_size(k)
            close(self, value, theta[k] - theta[k - 1])
            close(
                self,
                sd,
                math.sqrt(float(cov[k][k] + cov[k - 1][k - 1] - 2 * cov[k][k - 1])),
            )
        for bad in (0, 3):
            with self.assertRaises(ValueError):
                model.step_size(bad)

    def test_without_steps_equals_the_clock_model(self) -> None:
        """No step epoch gives ``fit_clock_model`` at relative 1e-12."""
        readings = [r for r in READINGS if r < STEPS[0]]
        absolute = [
            r + 0.35 + RATE * (r - R0) + 0.5 * DRIFT * (r - R0) ** 2 + e
            for r, e in zip(readings, NOISE[: len(readings)], strict=True)
        ]
        sds = SDS[: len(readings)]
        for degree in (1, 2):
            old = fit_clock_model(
                readings, absolute, sds, degree=degree, reference_reading=R0
            )
            new = fit_stepped_clock_model(
                readings, absolute, (), sds, degree=degree, reference_reading=R0
            )
            self.assertEqual(len(new.parameters), len(old.parameters))
            for u, v in zip(new.parameters, old.parameters, strict=True):
                close(self, u, v)
            for i in range(len(old.parameters)):
                for j in range(len(old.parameters)):
                    close(self, new.covariance[i][j], old.covariance[i][j])
            close(self, new.chi_squared, old.chi_squared)
            self.assertEqual(new.degrees_of_freedom, old.degrees_of_freedom)
            self.assertEqual(new.span, old.span)

    def test_refusals(self) -> None:
        """Empty segments, unordered steps and bad inputs are refused."""
        absolute = absolute_of(READINGS, NOISE)
        with self.assertRaises(ValueError):
            fit_stepped_clock_model(READINGS, absolute, (63500.0, 30000.0), SDS)
        with self.assertRaises(ValueError):
            fit_stepped_clock_model(READINGS, absolute, (30000.0, 30000.0), SDS)
        with self.assertRaises(ValueError):  # no comparison before the step
            fit_stepped_clock_model(READINGS, absolute, (-1.0,), SDS)
        with self.assertRaises(ValueError):  # no comparison after the step
            fit_stepped_clock_model(READINGS, absolute, (90000.0,), SDS)
        with self.assertRaises(ValueError):  # two steps between the same readings
            fit_stepped_clock_model(READINGS, absolute, (40000.0, 41000.0), SDS)
        with self.assertRaises(ValueError):
            fit_stepped_clock_model(READINGS, absolute, STEPS)
        with self.assertRaises(ValueError):
            fit_stepped_clock_model(READINGS, absolute, STEPS, SDS, degree=3)
        with self.assertRaises(ValueError):
            fit_stepped_clock_model(READINGS[:4], absolute[:4], (30000.0,), SDS[:4])
        # a comparison exactly at a step epoch belongs to the new segment
        model = fit_stepped_clock_model(READINGS, absolute, STEPS, SDS)
        self.assertEqual(model.segment_of(29999.999), 0)
        self.assertEqual(model.segment_of(30000.0), 1)
        self.assertEqual(model.segment_of(63500.0), 2)
        self.assertEqual(model.segments, 3)


class ExtrapolationError(unittest.TestCase):
    """The converted time carries the model error beyond the comparisons."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the shared model and the exact covariance once."""
        cls.absolute = absolute_of(READINGS, NOISE)
        cls.sigma = dense_covariance()
        cls.model = fit_stepped_clock_model(
            READINGS,
            cls.absolute,
            STEPS,
            covariance=cls.sigma,
            reference_reading=R0,
            relative_epoch=REL,
        )
        cls.theta, cls.cov, _ = exact_stepped_gls(
            READINGS, cls.absolute, cls.sigma, STEPS, R0, 2
        )

    def exact_parameter_variance(self, reading: float) -> Fraction:
        """Return ``g' C g`` from the exact covariance and the explicit gradient."""
        x = Fraction(reading) - Fraction(R0)
        k = segment_of(reading, STEPS)
        g = [Fraction(int(j == k)) for j in range(3)] + [x, x * x / 2]
        return sum(g[i] * self.cov[i][j] * g[j] for i in range(5) for j in range(5))

    def test_parameter_part_equals_exact_dense_gls(self) -> None:
        """Inside and outside the span the parameter variance is exact (1e-12)."""
        for reading in (10000.0, 45000.0, 86400.0, 90000.0, 120000.0, -5000.0):
            out = self.model.to_absolute(relative(reading))
            close(
                self,
                out.parameter_uncertainty,
                math.sqrt(self.exact_parameter_variance(reading)),
            )
            close(self, out.standard_uncertainty, out.parameter_uncertainty)
            self.assertEqual(out.model_error, 0.0)
            gradient_value = sum(
                float(g * t)
                for g, t in zip(
                    [Fraction(int(j == segment_of(reading, STEPS))) for j in range(3)]
                    + [
                        Fraction(reading) - Fraction(R0),
                        (Fraction(reading) - Fraction(R0)) ** 2 / 2,
                    ],
                    self.theta,
                    strict=True,
                )
            )
            self.assertLessEqual(
                abs(out.stamp.seconds - (reading + gradient_value)), 1e-9
            )

    def test_model_error_is_the_integrated_walk_variance(self) -> None:
        """``u_model = sqrt(q h^3 / 3)`` with ``h`` the distance from the span."""
        q = 4.7e-20
        for reading, h in (
            (90000.0, 3600.0),
            (120000.0, 33600.0),
            (86400.0, 0.0),
            (50000.0, 0.0),
            (-10000.0, 10000.0),
        ):
            out = self.model.to_absolute(relative(reading), frequency_walk=q)
            self.assertEqual(out.distance, h)
            close(self, out.model_error, math.sqrt(q * h**3 / 3.0))
            p = self.model.to_absolute(relative(reading))
            close(
                self,
                out.standard_uncertainty**2,
                p.standard_uncertainty**2 + q * h**3 / 3.0,
            )

    def test_components_add_in_quadrature_with_the_reading_error(self) -> None:
        """Total variance is parameter + model + (slope u_r)^2 (1e-12)."""
        q, ur = 2.0e-20, 0.004
        reading = 100000.0
        out = self.model.to_absolute(relative(reading), ur, q)
        x = reading - R0
        slope = 1.0 + self.model.parameters[3] + self.model.parameters[4] * x
        want = out.parameter_uncertainty**2 + out.model_error**2 + (slope * ur) ** 2
        close(self, out.standard_uncertainty**2, want)
        lo, hi = out.interval(2.0)
        # the stamp is of the order of 1e5 s, so its rounding is about 1e-11 s
        self.assertLessEqual(abs((hi - lo) - 4.0 * out.standard_uncertainty), 1e-9)
        close(self, (lo + hi) / 2.0, out.stamp.seconds)

    def test_refusals(self) -> None:
        """Wrong stamps and negative quantities are refused."""
        with self.assertRaises(ValueError):
            self.model.to_absolute(TimeStamp(1.0, TimeScale.TAI, "x"))
        with self.assertRaises(ValueError):
            self.model.to_absolute(TimeStamp(1.0, TimeScale.RELATIVE, "other"))
        with self.assertRaises(ValueError):
            self.model.to_absolute(relative(1.0), reading_sd=-1.0)
        with self.assertRaises(ValueError):
            self.model.to_absolute(relative(1.0), frequency_walk=-1e-20)
        out = self.model.to_absolute(relative(1.0))
        with self.assertRaises(ValueError):
            out.interval(0.0)

    def test_walk_variance_by_exact_discretised_covariance(self) -> None:
        """The ``q h^3 / 3`` law equals the exact trapezoid variance, n -> infinity.

        For a random walk on ``n`` steps of length ``h / n`` the trapezoid
        integral has the exact variance ``q d^3 sum w_i w_j min(i, j)`` with
        weights 1 and 1/2 at the last node, computed here in rational
        arithmetic; relative to ``q h^3 / 3`` it is ``1 - 1 / (4 n^2)``.
        """
        for n in (8, 32, 128):
            total = Fraction(0)
            for i in range(1, n + 1):
                for j in range(1, n + 1):
                    wi = Fraction(1, 2) if i == n else Fraction(1)
                    wj = Fraction(1, 2) if j == n else Fraction(1)
                    total += wi * wj * min(i, j)
            ratio = total / Fraction(n**3, 3)
            self.assertEqual(ratio, 1 - Fraction(1, 4 * n * n))
        self.assertLess(abs(float(ratio) - 1.0), 1e-4)


class ExtrapolationCoverage(unittest.TestCase):
    """Seeded refits: the interval with the model error covers, without it not."""

    def test_coverage_of_the_extrapolation_interval(self) -> None:
        """3000 refits of 14 comparisons, two steps and a walk beyond the span.

        The truth beyond the last comparison continues the model frequency
        with a random walk of intensity ``q`` (simulated on 100 steps and
        integrated by the trapezoid rule). The z-score of the converted time
        has mean 0, variance 1 and covers in 0.95 within four Monte Carlo
        standard errors; the parameter uncertainty alone does not.
        """
        rng = random.Random(20261203)
        q = 3.0e-18
        h_end = 40000.0
        target = READINGS[-1] + h_end
        n_walk = 100
        reps = 3000
        z_full: list[float] = []
        z_param: list[float] = []
        step_z: list[float] = []
        for _ in range(reps):
            noise = [rng.gauss(0.0, s) for s in SDS]
            absolute = absolute_of(READINGS, tuple(noise))
            model = fit_stepped_clock_model(
                READINGS, absolute, STEPS, SDS, reference_reading=R0, relative_epoch=REL
            )
            # random-walk frequency deviation integrated by the trapezoid rule
            delta = h_end / n_walk
            b = 0.0
            integral = 0.0
            for _ in range(n_walk):
                nb = b + rng.gauss(0.0, math.sqrt(q * delta))
                integral += 0.5 * (b + nb) * delta
                b = nb
            truth = target + true_difference(target) + integral
            out = model.to_absolute(relative(target), frequency_walk=q)
            z_full.append((truth - out.stamp.seconds) / out.standard_uncertainty)
            z_param.append((truth - out.stamp.seconds) / out.parameter_uncertainty)
            size, sd = model.step_size(1)
            step_z.append((size - (OFFSETS[1] - OFFSETS[0])) / sd)
        mean = math.fsum(z_full) / reps
        var = math.fsum((z - mean) ** 2 for z in z_full) / (reps - 1)
        cover = sum(abs(z) <= 1.96 for z in z_full) / reps
        mcse_cover = math.sqrt(0.95 * 0.05 / reps)
        self.assertLess(abs(mean), 4.0 / math.sqrt(reps))
        self.assertLess(abs(var - 1.0), 4.0 * math.sqrt(2.0 / (reps - 1)))
        self.assertLess(abs(cover - 0.95), 4.0 * mcse_cover)
        var_param = math.fsum(z * z for z in z_param) / reps
        self.assertGreater(var_param, 1.5)
        cover_param = sum(abs(z) <= 1.96 for z in z_param) / reps
        self.assertLess(cover_param, 0.90)
        step_mean = math.fsum(step_z) / reps
        step_var = math.fsum((z - step_mean) ** 2 for z in step_z) / (reps - 1)
        self.assertLess(abs(step_mean), 4.0 / math.sqrt(reps))
        self.assertLess(abs(step_var - 1.0), 4.0 * math.sqrt(2.0 / (reps - 1)))


if __name__ == "__main__":
    unittest.main()
