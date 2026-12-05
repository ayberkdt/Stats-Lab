"""Tests for the clock model between a relative clock and an absolute scale.

The roadmap fixtures contain no entry for this model (it is derived in the
library), so no fixture ID is cited. Oracles, all independent of the library
code path:

- the generalised least-squares solution recomputed in exact rational
  arithmetic (``fractions.Fraction``) from the same binary inputs, with a dense
  non-diagonal covariance, compared at relative 1e-12;
- the existing closed-form straight-line fit ``uncertis.measurement.fit_clock``
  for the offset-and-rate case;
- a central finite-difference Jacobian for the inverse conversion;
- seeded simulations compared within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-TIME-043], [EQ-MEAS-TIME-044], [EQ-MEAS-TIME-045],
    [EQ-MEAS-QC-002].

"""

from __future__ import annotations

import math
import random
import unittest
from fractions import Fraction

from uncertis.foundations.timescales import TimeScale, TimeStamp
from uncertis.measurement import (
    NTP_EPOCH,
    ClockModel,
    fit_clock,
    fit_clock_model,
    tai_to_offset_text,
    utc_text_to_tai,
)

REL = "logger run 4"
READINGS = (0.0, 7200.0, 21600.0, 36000.0, 57600.0, 72000.0, 86400.0)
R0 = 43200.0
# comparison differences T - r, with the offset 0.35 s, rate 3e-6 and drift
# 2e-10 1/s of the model plus fixed rounded disturbances (binary floats; the
# exact oracle uses their exact values)
TRUE = (0.35, 3.0e-6, 2.0e-10)
NOISE = (0.0011, -0.0007, 0.0004, -0.0012, 0.0009, 0.0002, -0.0005)
SDS = (0.0010, 0.0012, 0.0008, 0.0010, 0.0015, 0.0009, 0.0011)


def true_difference(r: float, params: tuple[float, ...] = TRUE) -> float:
    """Return ``a + rho x + c x^2 / 2`` of the model at a reading.

    References:
        [EQ-MEAS-TIME-043].

    """
    x = r - R0
    c = params[2] if len(params) == 3 else 0.0
    return params[0] + params[1] * x + 0.5 * c * x * x


def absolute_of(readings: tuple[float, ...], noise: tuple[float, ...]) -> list[float]:
    """Return the absolute times ``r + y(r) + noise`` as floats.

    References:
        [EQ-MEAS-TIME-043].

    """
    return [r + true_difference(r) + e for r, e in zip(readings, noise, strict=True)]


def dense_covariance() -> list[list[float]]:
    """Return a non-diagonal SPD covariance ``D + 0.5e-6 * 1 1' + 3e-7 v v'``.

    References:
        [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

    """
    v = (1.0, -1.0, 0.5, 0.0, 2.0, -0.5, 1.0)
    return [
        [
            (SDS[i] ** 2 if i == j else 0.0) + 0.5e-6 + 3e-7 * v[i] * v[j]
            for j in range(7)
        ]
        for i in range(7)
    ]


def exact_inverse(matrix: list[list[Fraction]]) -> list[list[Fraction]]:
    """Return the inverse by Gauss-Jordan elimination in exact arithmetic.

    References:
        [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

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


def exact_gls(
    readings: tuple[float, ...],
    absolute: list[float],
    sigma: list[list[float]],
    reference: float,
    degree: int,
) -> tuple[list[Fraction], list[list[Fraction]], Fraction]:
    """Return ``(theta, covariance, chi2)`` of the GLS fit in exact arithmetic.

    The normal equations are solved with ``Fraction`` and an exact inverse of
    the covariance of the comparisons, from the exact values of the float
    inputs.

    References:
        [EQ-MEAS-TIME-043].

    """
    p = degree + 1
    n = len(readings)
    x = [Fraction(r) - Fraction(reference) for r in readings]
    y = [Fraction(t) - Fraction(r) for t, r in zip(absolute, readings, strict=True)]
    design = [[Fraction(1), xi, xi * xi / 2][:p] for xi in x]
    w = exact_inverse([[Fraction(v) for v in row] for row in sigma])

    def mul(a: list[list[Fraction]], b: list[list[Fraction]]) -> list[list[Fraction]]:
        """Return the matrix product ``a b``."""
        return [
            [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
            for i in range(len(a))
        ]

    at = [[design[i][j] for i in range(n)] for j in range(p)]
    normal = mul(mul(at, w), design)
    cov = exact_inverse(normal)
    rhs = mul(mul(at, w), [[v] for v in y])
    theta = [sum(cov[i][k] * rhs[k][0] for k in range(p)) for i in range(p)]
    resid = [[y[i] - sum(design[i][k] * theta[k] for k in range(p))] for i in range(n)]
    chi2 = sum(resid[i][0] * mul(w, resid)[i][0] for i in range(n))
    return theta, cov, chi2


def diag(values: tuple[float, ...]) -> list[list[float]]:
    """Return the diagonal covariance of squared standard deviations.

    References:
        [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

    """
    n = len(values)
    return [[values[i] ** 2 if i == j else 0.0 for j in range(n)] for i in range(n)]


def close(test: unittest.TestCase, actual: float, expected: Fraction | float) -> None:
    """Assert equality at relative 1e-12 of the larger magnitude.

    References:
        [EQ-MEAS-TIME-043]. No mathematical equation is evaluated.

    """
    exp = float(expected)
    test.assertLessEqual(
        abs(actual - exp), 1e-12 * max(abs(exp), 1e-300), msg=f"{actual} vs {exp}"
    )


class FitAgainstExactGls(unittest.TestCase):
    """The fit equals the exact rational GLS solution."""

    def check(self, degree: int, sigma: list[list[float]], model: ClockModel) -> None:
        """Compare parameters, covariance and chi-squared with the exact route."""
        absolute = absolute_of(READINGS, NOISE)
        theta, cov, chi2 = exact_gls(READINGS, absolute, sigma, R0, degree)
        p = degree + 1
        self.assertEqual(len(model.parameters), p)
        for i in range(p):
            close(self, model.parameters[i], theta[i])
            for j in range(p):
                close(self, model.covariance[i][j], cov[i][j])
        close(self, model.chi_squared, chi2)
        self.assertEqual(model.degrees_of_freedom, 7 - p)

    def test_weighted_quadratic_equals_exact(self) -> None:
        """Offset, rate and drift with diagonal weights at relative 1e-12."""
        absolute = absolute_of(READINGS, NOISE)
        model = fit_clock_model(
            READINGS, absolute, SDS, reference_reading=R0, relative_epoch=REL
        )
        self.check(2, diag(SDS), model)

    def test_dense_gls_quadratic_equals_exact(self) -> None:
        """A dense covariance matrix gives the exact GLS solution at 1e-12."""
        absolute = absolute_of(READINGS, NOISE)
        model = fit_clock_model(
            READINGS,
            absolute,
            covariance=dense_covariance(),
            reference_reading=R0,
            relative_epoch=REL,
        )
        self.check(2, dense_covariance(), model)

    def test_dense_gls_straight_line_equals_exact(self) -> None:
        """Offset and rate with the dense covariance, degree 1."""
        absolute = absolute_of(READINGS, NOISE)
        model = fit_clock_model(
            READINGS,
            absolute,
            covariance=dense_covariance(),
            degree=1,
            reference_reading=R0,
            relative_epoch=REL,
        )
        self.check(1, dense_covariance(), model)

    def test_dense_differs_from_weighted(self) -> None:
        """The correlation matters: the dense and diagonal fits differ."""
        absolute = absolute_of(READINGS, NOISE)
        weighted = fit_clock_model(READINGS, absolute, SDS, reference_reading=R0)
        dense = fit_clock_model(
            READINGS, absolute, covariance=dense_covariance(), reference_reading=R0
        )
        self.assertGreater(abs(weighted.parameters[0] - dense.parameters[0]), 1e-6)

    def test_straight_line_equals_fit_clock(self) -> None:
        """With equal sds and r0 = 0 the fit is the closed form of ``fit_clock``."""
        absolute = absolute_of(READINGS, NOISE)
        sd = 0.001
        model = fit_clock_model(
            READINGS, absolute, [sd] * 7, degree=1, reference_reading=0.0
        )
        alignment = fit_clock(READINGS, absolute, sd)
        self.assertAlmostEqual(model.parameters[0], alignment.offset, delta=1e-12)
        self.assertLessEqual(
            abs(model.parameters[1] - alignment.drift), 1e-12 * abs(alignment.drift)
        )
        for i in range(2):
            for j in range(2):
                close(self, model.covariance[i][j], alignment.covariance[i][j])

    def test_mean_reference_is_default(self) -> None:
        """The default reference reading is the mean of the readings."""
        absolute = absolute_of(READINGS, NOISE)
        model = fit_clock_model(READINGS, absolute, SDS)
        self.assertEqual(model.reference_reading, math.fsum(READINGS) / 7)
        self.assertEqual(model.span, (0.0, 86400.0))

    def test_refusals(self) -> None:
        """Bad inputs raise ValueError."""
        absolute = absolute_of(READINGS, NOISE)
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS, absolute)
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS, absolute, SDS, covariance=dense_covariance())
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS, absolute, (0.001,) * 6)
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS, absolute, (0.001,) * 6 + (0.0,))
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS[:2], absolute[:2], SDS[:2])
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS, absolute, SDS, degree=3)
        bad = dense_covariance()
        bad[0][0] = -1.0
        with self.assertRaises(ValueError):
            fit_clock_model(READINGS, absolute, covariance=bad)
        with self.assertRaises(ValueError):
            fit_clock_model((5.0,) * 7, absolute, SDS)


class ConversionTests(unittest.TestCase):
    """Converted times and their uncertainty."""

    @classmethod
    def setUpClass(cls) -> None:
        """Fit the dense quadratic model once and its exact counterpart."""
        cls.absolute = absolute_of(READINGS, NOISE)
        cls.model = fit_clock_model(
            READINGS,
            cls.absolute,
            covariance=dense_covariance(),
            reference_reading=R0,
            relative_epoch=REL,
            absolute_scale=TimeScale.TAI,
            absolute_epoch=NTP_EPOCH,
        )
        cls.theta, cls.cov, _ = exact_gls(
            READINGS, cls.absolute, dense_covariance(), R0, 2
        )

    def exact_variance(self, vector: list[Fraction]) -> Fraction:
        """Return ``v' C v`` with the exact covariance."""
        return sum(
            vector[i] * self.cov[i][j] * vector[j] for i in range(3) for j in range(3)
        )

    def test_forward_value_and_uncertainty_equal_exact(self) -> None:
        """Converted time and variance equal the exact evaluation at 1e-12."""
        for r in (0.0, 10000.0, 43200.0, 80000.0):
            for u_r in (0.0, 2e-4):
                out = self.model.to_absolute(TimeStamp(r, TimeScale.RELATIVE, REL), u_r)
                x = Fraction(r) - Fraction(R0)
                g = [Fraction(1), x, x * x / 2]
                y = sum(gi * ti for gi, ti in zip(g, self.theta, strict=True))
                slope = 1 + self.theta[1] + self.theta[2] * x
                var = self.exact_variance(g) + slope**2 * Fraction(u_r) ** 2
                # the stamp holds r + y: allow float rounding of a 1e5 s value
                self.assertLessEqual(
                    abs(out.stamp.seconds - float(Fraction(r) + y)), 1e-11
                )
                close(self, out.standard_uncertainty, math.sqrt(var))
                self.assertFalse(out.extrapolated)
                self.assertEqual(out.stamp.scale, TimeScale.TAI)
                self.assertEqual(out.stamp.epoch, NTP_EPOCH)

    def test_extrapolation_flag_and_growth(self) -> None:
        """Outside the compared span the flag is set and the uncertainty grows."""
        inside = self.model.to_absolute(TimeStamp(80000.0, TimeScale.RELATIVE, REL))
        outside = self.model.to_absolute(TimeStamp(400000.0, TimeScale.RELATIVE, REL))
        self.assertTrue(outside.extrapolated)
        self.assertGreater(
            outside.standard_uncertainty, 50 * inside.standard_uncertainty
        )

    def test_inverse_round_trip(self) -> None:
        """to_relative(to_absolute(r)) returns r to 1e-12 relative to the span."""
        for r in (0.0, 5000.0, 43200.0, 86400.0, 200000.0, -30000.0):
            there = self.model.to_absolute(TimeStamp(r, TimeScale.RELATIVE, REL))
            back, _ = self.model.to_relative(there.stamp)
            self.assertLessEqual(abs(back.seconds - r), 1e-9, msg=str(r))
            self.assertEqual(back.scale, TimeScale.RELATIVE)
            self.assertEqual(back.epoch, REL)

    def test_inverse_uncertainty_equals_finite_difference_delta_method(self) -> None:
        """The implicit-function variance equals ``J C J'`` with a numeric Jacobian.

        The root ``x(theta, T)`` is perturbed in each parameter and in ``T`` by
        central differences; the Jacobian is combined with the exact
        covariance. Agreement is to 1e-6 relative (the difference quotient).
        """
        t = 3.0e9 + 60000.0
        t_stamp = TimeStamp(t, TimeScale.TAI, NTP_EPOCH)
        u_t = 3e-4
        _, u_x = self.model.to_relative(t_stamp, u_t)

        def root(theta: tuple[float, float, float], big_t: float) -> float:
            """Solve ``x + a + rho x + c x^2 / 2 = T - r0`` by bisection and Newton."""
            a, rho, c = theta
            q = big_t - R0 - a
            x = q
            for _ in range(100):
                f = x * (1.0 + rho) + 0.5 * c * x * x - q
                x -= f / (1.0 + rho + c * x)
            return x

        base = tuple(float(v) for v in self.theta)
        steps = (1e-6, 1e-9, 1e-14)
        jac: list[float] = []
        for i in range(3):
            up = list(base)
            dn = list(base)
            up[i] += steps[i]
            dn[i] -= steps[i]
            jac.append(
                (root(tuple(up), t) - root(tuple(dn), t))  # type: ignore[arg-type]
                / (2 * steps[i])
            )
        jac.append((root(tuple(base), t + 1.0) - root(tuple(base), t - 1.0)) / 2.0)  # type: ignore[arg-type]
        cov4 = [[float(self.cov[i][j]) for j in range(3)] + [0.0] for i in range(3)]
        cov4.append([0.0, 0.0, 0.0, u_t**2])
        var = sum(jac[i] * cov4[i][j] * jac[j] for i in range(4) for j in range(4))
        self.assertLessEqual(abs(u_x - math.sqrt(var)), 1e-6 * u_x)

    def test_elapsed_uses_shared_parameters(self) -> None:
        """Elapsed absolute time: exact variance, and not the sum of two variances."""
        r1, r2 = 20000.0, 70000.0
        s1 = TimeStamp(r1, TimeScale.RELATIVE, REL)
        s2 = TimeStamp(r2, TimeScale.RELATIVE, REL)
        value, sd = self.model.elapsed_absolute(s1, s2, 1e-4, 2e-4)
        x1, x2 = Fraction(r1) - Fraction(R0), Fraction(r2) - Fraction(R0)
        g1 = [Fraction(1), x1, x1 * x1 / 2]
        g2 = [Fraction(1), x2, x2 * x2 / 2]
        diff = [b - a for a, b in zip(g1, g2, strict=True)]
        s_1 = 1 + self.theta[1] + self.theta[2] * x1
        s_2 = 1 + self.theta[1] + self.theta[2] * x2
        var = (
            self.exact_variance(diff)
            + s_1**2 * Fraction(1e-4) ** 2
            + s_2**2 * Fraction(2e-4) ** 2
        )
        close(self, sd, math.sqrt(var))
        expected = (r2 - r1) + sum(d * t for d, t in zip(diff, self.theta, strict=True))
        self.assertLessEqual(abs(value - float(expected)), 1e-11)
        c1 = self.model.to_absolute(s1, 1e-4)
        c2 = self.model.to_absolute(s2, 2e-4)
        naive = math.hypot(c1.standard_uncertainty, c2.standard_uncertainty)
        self.assertGreater(abs(naive - sd), 1e-5)

    def test_wrong_stamps_refused(self) -> None:
        """Wrong scale, epoch or negative uncertainty raise ValueError."""
        with self.assertRaises(ValueError):
            self.model.to_absolute(TimeStamp(1.0, TimeScale.TAI, REL))
        with self.assertRaises(ValueError):
            self.model.to_absolute(TimeStamp(1.0, TimeScale.RELATIVE, "other"))
        with self.assertRaises(ValueError):
            self.model.to_absolute(TimeStamp(1.0, TimeScale.RELATIVE, REL), -1.0)
        with self.assertRaises(ValueError):
            self.model.to_relative(TimeStamp(1.0, TimeScale.GPS, NTP_EPOCH))
        with self.assertRaises(ValueError):
            self.model.to_relative(TimeStamp(1.0, TimeScale.TAI, "other"))
        with self.assertRaises(ValueError):
            self.model.elapsed_absolute(
                TimeStamp(1.0, TimeScale.RELATIVE, REL),
                TimeStamp(2.0, TimeScale.RELATIVE, REL),
                -1.0,
            )
        with self.assertRaises(ValueError):
            ClockModel(
                0.0, (1.0,), ((1.0,),), 0.0, 0, (0.0, 1.0), REL, TimeScale.TAI, "e"
            )

    def test_no_real_inverse_refused(self) -> None:
        """A strong negative drift has no real root far outside the span."""
        model = ClockModel(
            0.0,
            (0.0, 0.0, -1e-3),
            ((1e-6, 0.0, 0.0), (0.0, 1e-12, 0.0), (0.0, 0.0, 1e-20)),
            0.0,
            4,
            (0.0, 1.0),
            REL,
            TimeScale.TAI,
            "abs",
        )
        with self.assertRaises(ValueError):
            model.to_relative(TimeStamp(1000.0, TimeScale.TAI, "abs"))


class CalendarChainTests(unittest.TestCase):
    """A logger reading becomes a TAI stamp and a local calendar text."""

    def test_logger_reading_to_local_text(self) -> None:
        """A perfect clock (a = start, rho = 0) maps r to the TAI stamp and its text."""
        start = utc_text_to_tai("2026-12-03T06:00:00Z")
        readings = (0.0, 1000.0, 2000.0, 3000.0)
        absolute = [start.seconds + r for r in readings]
        model = fit_clock_model(
            readings,
            absolute,
            (0.001,) * 4,
            degree=1,
            reference_reading=0.0,
            relative_epoch=REL,
            absolute_scale=TimeScale.TAI,
            absolute_epoch=NTP_EPOCH,
        )
        self.assertLessEqual(abs(model.parameters[0] - start.seconds), 1e-6)
        self.assertLessEqual(abs(model.parameters[1]), 1e-9)
        out = model.to_absolute(TimeStamp(3600.0, TimeScale.RELATIVE, REL))
        text = tai_to_offset_text(
            TimeStamp(round(out.stamp.seconds), TimeScale.TAI, NTP_EPOCH), 330
        )
        self.assertEqual(text, "2026-12-03T12:30:00+05:30")


class CoverageTests(unittest.TestCase):
    """Seeded coverage of the propagated uncertainty."""

    def test_coverage_of_converted_time(self) -> None:
        """4000 refits: the z-score of a converted time is standard normal.

        Truth is the quadratic model; the comparisons carry independent normal
        errors with the stated sds. The fraction with ``|z| < 1.96`` is
        compared with 0.95 within four binomial standard errors, the mean and
        variance of ``z`` and the mean of ``chi^2`` within four MCSE. The
        extrapolated reading and the elapsed time are checked the same way.
        """
        rng = random.Random(20261203)
        n_rep = 4000
        sds = (0.001, 0.0012, 0.0008, 0.001, 0.0015, 0.0009, 0.0011)
        at = TimeStamp(30000.0, TimeScale.RELATIVE, REL)
        far = TimeStamp(140000.0, TimeScale.RELATIVE, REL)
        start = TimeStamp(10000.0, TimeScale.RELATIVE, REL)
        end = TimeStamp(80000.0, TimeScale.RELATIVE, REL)
        z_in: list[float] = []
        z_far: list[float] = []
        z_el: list[float] = []
        chi2: list[float] = []
        truth_in = 30000.0 + true_difference(30000.0)
        truth_far = 140000.0 + true_difference(140000.0)
        truth_el = (
            (80000.0 - 10000.0) + true_difference(80000.0) - true_difference(10000.0)
        )
        for _ in range(n_rep):
            absolute = [
                r + true_difference(r) + rng.gauss(0.0, s)
                for r, s in zip(READINGS, sds, strict=True)
            ]
            model = fit_clock_model(
                READINGS, absolute, sds, reference_reading=R0, relative_epoch=REL
            )
            chi2.append(model.chi_squared)
            c = model.to_absolute(at)
            z_in.append((c.stamp.seconds - truth_in) / c.standard_uncertainty)
            f = model.to_absolute(far)
            z_far.append((f.stamp.seconds - truth_far) / f.standard_uncertainty)
            assert f.extrapolated
            value, sd = model.elapsed_absolute(start, end)
            z_el.append((value - truth_el) / sd)
        for z in (z_in, z_far, z_el):
            mean = sum(z) / n_rep
            var = sum((v - mean) ** 2 for v in z) / (n_rep - 1)
            cover = sum(abs(v) < 1.96 for v in z) / n_rep
            self.assertLess(abs(mean), 4.0 / math.sqrt(n_rep))
            self.assertLess(abs(var - 1.0), 4.0 * math.sqrt(2.0 / (n_rep - 1)))
            self.assertLess(abs(cover - 0.95), 4.0 * math.sqrt(0.95 * 0.05 / n_rep))
        # chi-squared with 7 - 3 = 4 degrees of freedom: mean 4, variance 8
        mean_chi2 = sum(chi2) / n_rep
        self.assertLess(abs(mean_chi2 - 4.0), 4.0 * math.sqrt(8.0 / n_rep))


if __name__ == "__main__":
    unittest.main()
