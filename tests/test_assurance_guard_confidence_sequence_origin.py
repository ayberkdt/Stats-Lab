"""Confidence sequences for a normal mean must follow the origin and the unit.

Moving every reading by one constant moves the bounds of a confidence
sequence for the mean by that constant and leaves the radii alone; scaling
the readings by a power of two scales the bounds and the radii. The readings
are multiples of 1/1024, so each shifted or scaled copy is an exact double.

Expected values come from exact arithmetic on the readings themselves: the
running mean and the running variance ``mean(X^2) - mean_n^2`` (divisor
``n``) of the closed form (36)-(37) of Wang and Ramdas, and the quantities
``m_k``, ``s2_k`` and ``SS_n`` of the predictable plug-in estimates are
evaluated with ``fractions.Fraction``. Only the data-free factor of the
radius, ``(n + c^2)(1 - u) / ((n + c^2) u - c^2)``, is evaluated in floating
point from its formula.

References:
    [EQ-MEAS-PLAN-033], [EQ-MEAS-PLAN-034], [EQ-MEAS-PLAN-082],
    [EQ-MEAS-PLAN-083], [REF-WANG-RAMDAS-2024-TTEST]. Each case names its
    closed form.

"""

from __future__ import annotations

import math
import unittest
from fractions import Fraction

from uncertis.measurement.design.sequential.betting import (
    gaussian_t_confidence_sequence,
    gaussian_t_log_e_process,
)
from uncertis.measurement.design.universal_inference.normal_mean import (
    predictable_normal_estimates,
    universal_t_confidence_sequence,
    universal_t_log_e_process,
)

UNITS = [1523, -2210, 3891, -402, 77, 2950, -3120, 1004, -1777, 3302, -655, 2418]
SAMPLE = [v / 1024.0 for v in UNITS]
EPS = 2.0**-52


def moved(offset: float = 0.0, exponent: int = 0) -> list[float]:
    """Return ``2**exponent * (offset + v)`` for the readings; exact here."""
    return [math.ldexp(offset + v, exponent) for v in SAMPLE]


def exact_gaussian_bounds(
    values: list[float], alpha: float, c: float
) -> list[tuple[float, float]]:
    """Return the bounds ``mean_n -+ radius_n`` of equations (36) and (37).

    The mean and the variance ``mean(X^2) - mean_n^2`` are exact rationals;
    the factor of the radius is evaluated from its formula.

    References:
        [EQ-MEAS-PLAN-034].

    """
    out: list[tuple[float, float]] = []
    c2 = c * c
    exact = [Fraction(v) for v in values]
    for n in range(1, len(values) + 1):
        mean = sum(exact[:n]) / n
        spread = sum(v * v for v in exact[:n]) / n - mean * mean
        u = (alpha * alpha * c2 / (n + c2)) ** (1.0 / n)
        den = (n + c2) * u - c2
        if den <= 0.0:
            out.append((-math.inf, math.inf))
            continue
        factor = (n + c2) * (1.0 - u) / den
        radius = math.sqrt(factor * float(spread))
        out.append((float(mean) - radius, float(mean) + radius))
    return out


def running(bounds: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Return the running intersection of a list of intervals."""
    lo, up = -math.inf, math.inf
    out = []
    for low, high in bounds:
        lo, up = max(lo, low), min(up, high)
        out.append((lo, up))
    return out


class GaussianSequenceTests(unittest.TestCase):
    """``gaussian_t_confidence_sequence`` for readings of any origin and unit."""

    def check(
        self, values: list[float], want: list[tuple[float, float]], factor: float
    ) -> None:
        """Compare the sequence with the exact bounds, ``factor`` scaling the unit."""
        got = gaussian_t_confidence_sequence(values, running_intersection=False)
        for n, (low, high) in enumerate(want):
            if not math.isfinite(low):
                self.assertEqual((got.lower[n], got.upper[n]), (low, high))
                continue
            radius = (high - low) / 2.0 * factor
            for value, target in ((got.lower[n], low), (got.upper[n], high)):
                target *= factor
                tolerance = 4.0 * EPS * abs(target) + 1e-12 * radius
                self.assertLessEqual(abs(value - target), tolerance, (n, value, target))

    def test_unshifted_bounds_are_the_exact_ones(self) -> None:
        """The neighbour at unit scale and origin, where the old code worked."""
        self.check(SAMPLE, exact_gaussian_bounds(SAMPLE, 0.05, 1.0), 1.0)

    def test_offsets_of_either_sign(self) -> None:
        """Offsets from 2**10 to +-2**40 move the bounds by the offset."""
        for shift in (10, 20, 30, 40):
            for sign in (1.0, -1.0):
                offset = sign * 2.0**shift
                with self.subTest(offset=offset):
                    values = moved(offset)
                    want = exact_gaussian_bounds(values, 0.05, 1.0)
                    self.check(values, want, 1.0)

    def test_offset_with_other_levels_and_scales_c(self) -> None:
        """The same holds for other levels and other prior scales ``c``."""
        for alpha, c in ((0.01, 0.5), (0.2, 3.0)):
            with self.subTest(alpha=alpha, c=c):
                values = moved(2.0**40)
                got = gaussian_t_confidence_sequence(
                    values, alpha, c=c, running_intersection=False
                )
                want = exact_gaussian_bounds(values, alpha, c)
                for n, (low, high) in enumerate(want):
                    if math.isfinite(low):
                        tol = 4.0 * EPS * 2.0**40 + 1e-12 * (high - low)
                        self.assertLessEqual(abs(got.lower[n] - low), tol)
                        self.assertLessEqual(abs(got.upper[n] - high), tol)

    def test_running_intersection_at_an_offset(self) -> None:
        """The default intersection over time agrees with the exact one."""
        values = moved(2.0**20)
        want = running(exact_gaussian_bounds(values, 0.05, 1.0))
        got = gaussian_t_confidence_sequence(values)
        for n, (low, high) in enumerate(want):
            if math.isfinite(low):
                tol = 4.0 * EPS * 2.0**20 + 1e-12 * (high - low)
                self.assertLessEqual(abs(got.lower[n] - low), tol, n)
                self.assertLessEqual(abs(got.upper[n] - high), tol, n)
            else:
                self.assertEqual((got.lower[n], got.upper[n]), (low, high))

    def test_scale_of_the_unit(self) -> None:
        """Readings from 2**-1000 to 2**1000 give the scaled exact bounds."""
        base = exact_gaussian_bounds(SAMPLE, 0.05, 1.0)
        for exponent in (-1000, -531, 332, 531, 1000):
            with self.subTest(exponent=exponent):
                self.check(moved(0.0, exponent), base, math.ldexp(1.0, exponent))

    def test_constant_readings_give_a_point(self) -> None:
        """Equal readings have zero spread and a degenerate interval."""
        for offset in (0.0, 2.0**40):
            with self.subTest(offset=offset):
                got = gaussian_t_confidence_sequence([offset + 0.5] * 60)
                self.assertEqual(got.lower[-1], offset + 0.5)
                self.assertEqual(got.upper[-1], offset + 0.5)

    def test_empty_input_is_refused(self) -> None:
        """No observation is an error, as before."""
        with self.assertRaises(ValueError):
            gaussian_t_confidence_sequence([])


def exact_log_g(values: list[float], mu0: float, c: float) -> list[float]:
    """Return ``log G_n(c)`` from exact sums of the deviations.

    References:
        [EQ-MEAS-PLAN-033].

    """
    c2 = c * c
    centre = Fraction(mu0)
    out = []
    s = Fraction(0)
    v = Fraction(0)
    for n, x in enumerate(values, start=1):
        d = Fraction(x) - centre
        s += d
        v += d * d
        a = (n + Fraction(c2)) * v
        out.append(
            0.5 * math.log(c2 / (n + c2)) + 0.5 * n * math.log(float(a / (a - s * s)))
        )
    return out


class GaussianLogEProcessTests(unittest.TestCase):
    """``gaussian_t_log_e_process`` for readings of any origin and unit."""

    def test_unscaled_values_are_the_exact_ones(self) -> None:
        """The value from exact sums, at unit scale."""
        want = exact_log_g(SAMPLE, 0.25, 1.0)
        got = gaussian_t_log_e_process(SAMPLE, 0.25)
        for n, (a, b) in enumerate(zip(got, want, strict=True)):
            self.assertLessEqual(abs(a - b), 1e-12 * (1.0 + abs(b)), n)

    def test_common_shift_of_readings_and_null_mean(self) -> None:
        """Shifting readings and ``mu0`` together leaves every value unchanged."""
        base = gaussian_t_log_e_process(SAMPLE, 0.25)
        for offset in (2.0**20, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                got = gaussian_t_log_e_process(moved(offset), offset + 0.25)
                self.assertEqual(got, base)

    def test_scale_of_the_unit(self) -> None:
        """The process has no unit: readings and ``mu0`` scaled together agree."""
        want = exact_log_g(SAMPLE, 0.25, 1.0)
        for exponent in (-1000, -531, -100, 100, 531, 1000):
            with self.subTest(exponent=exponent):
                got = gaussian_t_log_e_process(
                    moved(0.0, exponent), math.ldexp(0.25, exponent)
                )
                for n, (a, b) in enumerate(zip(got, want, strict=True)):
                    self.assertLessEqual(abs(a - b), 1e-12 * (1.0 + abs(b)), n)

    def test_first_reading_equal_to_the_null_is_still_refused(self) -> None:
        """A first deviation of zero is refused at any origin or unit."""
        for exponent, offset in ((0, 0.0), (-600, 0.0), (600, 0.0), (0, 2.0**40)):
            values = moved(offset, exponent)
            with self.subTest(exponent=exponent, offset=offset):
                with self.assertRaisesRegex(ValueError, "must differ from mu0"):
                    gaussian_t_log_e_process(values, values[0])


def exact_estimates(
    values: list[float], prior_mean: float, prior_scale: float
) -> list[tuple[Fraction, Fraction]]:
    """Return exact ``(m_k, s2_k)`` for ``w = nu = 1`` before each reading.

    References:
        [EQ-MEAS-PLAN-082].

    """
    out = []
    exact = [Fraction(v) for v in values]
    mu = Fraction(prior_mean)
    var = Fraction(prior_scale) ** 2
    for k in range(len(values)):
        head = exact[:k]
        m = (mu + sum(head)) / (1 + k)
        if k:
            mean = sum(head) / k
            ss = sum((v - mean) ** 2 for v in head)
        else:
            ss = Fraction(0)
        out.append((m, (var + ss) / (1 + k)))
    return out


def exact_universal_bounds(
    values: list[float], prior_mean: float
) -> list[tuple[float, float, float, float]]:
    """Return ``(low, high, B / gap, sum |terms|)`` of equation (83) for each n.

    ``xbar_n -+ sqrt((B_n - SS_n) / n)`` with ``B_n = n exp((2/n)(log(1/alpha) -
    A_n)) / (2 pi e)`` at ``alpha = 0.05`` and the default prior; the mean,
    ``SS_n`` and the predictable estimates are exact rationals. The last two
    entries bound how a rounding of ``A_n`` reaches the radius.

    References:
        [EQ-MEAS-PLAN-083].

    """
    alpha = 0.05
    estimates = exact_estimates(values, prior_mean, 1.0)
    exact = [Fraction(v) for v in values]
    out = []
    acc = 0.0
    terms = 0.0
    for n in range(1, len(values) + 1):
        m, s2 = estimates[n - 1]
        residual = exact[n - 1] - m
        term = -0.5 * (math.log(2.0 * math.pi) + math.log(float(s2))) - float(
            residual * residual / (2 * s2)
        )
        acc += term
        terms += abs(term)
        mean = sum(exact[:n]) / n
        ss = float(sum((v - mean) ** 2 for v in exact[:n]))
        log_b = (
            math.log(n)
            - math.log(2.0 * math.pi * math.e)
            + (2.0 / n) * (math.log(1.0 / alpha) - acc)
        )
        if log_b > 709.0:
            out.append((-math.inf, math.inf, 1.0, terms))
            continue
        big_b = math.exp(log_b)
        gap = big_b - ss
        radius = math.sqrt(max(gap, 0.0) / n)
        amp = big_b / gap if gap > 0.0 else 1.0
        out.append((float(mean) - radius, float(mean) + radius, amp, terms))
    return out


def exact_log_e(values: list[float], mu0: float, prior_mean: float) -> list[float]:
    """Return ``log E_n = A_n + (n/2) log(2 pi e V_n / n)`` from exact sums.

    ``A_n`` uses the exact predictable estimates and ``V_n`` is the exact sum
    of squared deviations from ``mu0``; the entries before the first reading
    that differs from ``mu0`` are ``-inf``.

    References:
        [EQ-MEAS-PLAN-082].

    """
    estimates = exact_estimates(values, prior_mean, 1.0)
    exact = [Fraction(v) for v in values]
    out = []
    acc = 0.0
    v = Fraction(0)
    for n in range(1, len(values) + 1):
        m, s2 = estimates[n - 1]
        residual = exact[n - 1] - m
        acc += -0.5 * (math.log(2.0 * math.pi) + math.log(float(s2)))
        acc -= float(residual * residual / (2 * s2))
        v += (exact[n - 1] - Fraction(mu0)) ** 2
        if v == 0:
            out.append(-math.inf)
        else:
            out.append(
                acc
                + 0.5 * n * (math.log(2.0 * math.pi * math.e) + math.log(float(v / n)))
            )
    return out


class UniversalLogEProcessTests(unittest.TestCase):
    """``universal_t_log_e_process`` follows the origin of readings, null and prior."""

    def check(self, values: list[float], mu0: float, prior_mean: float) -> None:
        """Compare with the exact evaluation, entry by entry."""
        got = universal_t_log_e_process(values, mu0, prior_mean=prior_mean)
        want = exact_log_e(values, mu0, prior_mean)
        for n, (a, b) in enumerate(zip(got, want, strict=True)):
            if math.isinf(b):
                self.assertEqual(a, b, n)
            else:
                self.assertLessEqual(abs(a - b), 1e-12 * (1.0 + abs(b)), (n, a, b))

    def test_unshifted_values(self) -> None:
        """The neighbour at unit scale and origin."""
        self.check(SAMPLE, 0.25, 0.5)

    def test_shift_of_readings_null_mean_and_prior(self) -> None:
        """Moving all three by one offset leaves the log e-values unchanged."""
        for offset in (2.0**20, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                self.check(moved(offset), offset + 0.25, offset + 0.5)

    def test_leading_readings_equal_to_the_null_give_minus_infinity(self) -> None:
        """Readings equal to ``mu0`` give ``-inf`` until the first deviation."""
        for offset in (0.0, 2.0**40):
            values = [offset] * 3 + moved(offset)[:5]
            with self.subTest(offset=offset):
                got = universal_t_log_e_process(values, offset, prior_mean=offset)
                self.assertEqual(got[:3], (-math.inf,) * 3)
                self.assertTrue(all(math.isfinite(v) for v in got[3:]))
                self.check(values, offset, offset)

    def test_overflowing_squares_are_refused(self) -> None:
        """Readings of order 2**531 raise ``ValueError`` with a reason."""
        with self.assertRaises(ValueError):
            universal_t_log_e_process(moved(0.0, 531), 0.0)


class UniversalSequenceTests(unittest.TestCase):
    """The predictable estimates and the universal-inference sequence."""

    def test_estimates_follow_an_offset_of_data_and_prior(self) -> None:
        """Readings and prior mean moved together: exact ``m_k`` and ``s2_k``."""
        for offset in (2.0**20, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                values = moved(offset)
                got = predictable_normal_estimates(values, prior_mean=offset + 0.5)
                want = exact_estimates(values, offset + 0.5, 1.0)
                for k, ((m, s2), (wm, ws)) in enumerate(zip(got, want, strict=True)):
                    self.assertLessEqual(abs(m - float(wm)), 2.0 * EPS * abs(m), k)
                    self.assertLessEqual(abs(s2 - float(ws)), 1e-13 * float(ws), k)

    def test_estimates_at_a_large_unit(self) -> None:
        """Readings of order 2**332 give the exact variance estimate."""
        values = moved(0.0, 332)
        got = predictable_normal_estimates(values, prior_mean=0.0)
        want = exact_estimates(values, 0.0, 1.0)
        for k, ((m, s2), (wm, ws)) in enumerate(zip(got, want, strict=True)):
            self.assertLessEqual(abs(s2 - float(ws)), 1e-13 * float(ws), k)
            self.assertLessEqual(abs(m - float(wm)), 4.0 * EPS * abs(float(wm)), k)

    def test_overflowing_squares_are_refused_with_a_reason(self) -> None:
        """Readings of order 2**531 raise ``ValueError``, not ``OverflowError``."""
        values = moved(0.0, 531)
        with self.assertRaises(ValueError):
            predictable_normal_estimates(values)
        with self.assertRaises(ValueError):
            universal_t_confidence_sequence(values)

    def check_bounds(
        self, values: list[float], prior_mean: float, tolerance_floor: float
    ) -> None:
        """Compare the sequence with the exact closed form of equation (83)."""
        got = universal_t_confidence_sequence(
            values, prior_mean=prior_mean, running_intersection=False
        )
        want = exact_universal_bounds(values, prior_mean)
        for n, (low, high, amp, terms) in enumerate(want):
            if math.isinf(low):
                self.assertEqual((got.lower[n], got.upper[n]), (low, high), n)
                continue
            radius = (high - low) / 2.0
            rel = amp * (4.0 * EPS * terms + 1e-12)
            for value, target in ((got.lower[n], low), (got.upper[n], high)):
                tolerance = tolerance_floor + rel * radius
                self.assertLessEqual(abs(value - target), tolerance, (n, value, target))

    def test_confidence_sequence_follows_an_offset(self) -> None:
        """Offsets with the prior mean moved along give the exact shifted bounds."""
        for offset in (2.0**20, 2.0**40, -(2.0**40)):
            with self.subTest(offset=offset):
                self.check_bounds(moved(offset), offset + 0.5, 4.0 * EPS * abs(offset))

    def test_confidence_sequence_at_a_large_unit(self) -> None:
        """Readings of order 2**332 give the exact closed-form bounds."""
        values = moved(0.0, 332)
        self.check_bounds(values, 0.0, 4.0 * EPS * 2.0**335)

    def test_confidence_sequence_at_unit_scale(self) -> None:
        """The neighbour at unit scale and origin."""
        self.check_bounds(SAMPLE, 0.5, 4.0 * EPS)


if __name__ == "__main__":
    unittest.main()
