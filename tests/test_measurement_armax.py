"""Tests for ARMAX, output-error identification and second-order cascades.

No roadmap fixture prints a number for these methods, so every expected value
is one of three things: an analytic identity recomputed here by an
independent route (a direct-form recursion, a finite-difference Jacobian, the
normal equations of the extended regression, the analytic Butterworth
magnitude), an exact recovery of known parameters from noise-free data, or a
seeded Monte Carlo statement within a few Monte Carlo standard errors (MCSE).
The simulators below are written independently of the module under test.
"""

from __future__ import annotations

import cmath
import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    ArmaxFit,
    CascadeResponse,
    OutputErrorFit,
    SecondOrderSection,
    armax_fit,
    arx_fit,
    cascade_filter,
    cascade_frequency_response,
    cascade_polynomials,
    iir_filter_covariance,
    output_error_fit,
    sections_from_zpk,
)
from uncertis.numerics.linalg import inverse_spd


def close(case: unittest.TestCase, got: float, want: float, rel: float) -> None:
    """Assert ``got`` equals ``want`` within a relative tolerance.

    Args:
        case: The running test case.
        got: Computed value.
        want: Reference value.
        rel: Relative tolerance.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    case.assertLessEqual(abs(got - want), rel * max(abs(want), 1e-300))


def sim_armax(
    a: Sequence[float],
    b: Sequence[float],
    c: Sequence[float],
    u: Sequence[float],
    e: Sequence[float],
    delay: int = 1,
) -> list[float]:
    """Simulate ``A y = q^-k B u + C e`` from rest.

    Args:
        a: ``a_1 ..``.
        b: ``b_1 ..``.
        c: ``c_1 ..``.
        u: Input.
        e: Innovations.
        delay: Input delay.

    Returns:
        The output series.

    References:
        [EQ-MEAS-SIG-050]. No mathematical equation is evaluated.

    """
    y: list[float] = []
    for t in range(len(u)):
        v = e[t]
        v += sum(c[j] * e[t - j - 1] for j in range(len(c)) if t - j - 1 >= 0)
        v += sum(b[j] * u[t - delay - j] for j in range(len(b)) if t - delay - j >= 0)
        v -= sum(a[j] * y[t - j - 1] for j in range(len(a)) if t - j - 1 >= 0)
        y.append(v)
    return y


def sim_oe(
    b: Sequence[float], f: Sequence[float], u: Sequence[float], delay: int = 1
) -> list[float]:
    """Simulate ``w = q^-k B / F u`` from rest.

    Args:
        b: ``b_1 ..``.
        f: ``f_1 ..``.
        u: Input.
        delay: Input delay.

    Returns:
        The noise-free output.

    References:
        [EQ-MEAS-SIG-052]. No mathematical equation is evaluated.

    """
    w: list[float] = []
    for t in range(len(u)):
        v = sum(b[j] * u[t - delay - j] for j in range(len(b)) if t - delay - j >= 0)
        v -= sum(f[j] * w[t - j - 1] for j in range(len(f)) if t - j - 1 >= 0)
        w.append(v)
    return w


class ArmaxTests(unittest.TestCase):
    """Extended least squares for ARMAX(na, nb, nc)."""

    def test_nc_zero_is_arx(self) -> None:
        """With ``nc = 0`` the fit equals the ARX estimate and covariance."""
        rng = random.Random(11)
        u = [rng.gauss(0.0, 1.0) for _ in range(150)]
        e = [rng.gauss(0.0, 0.3) for _ in range(150)]
        y = sim_armax((-0.7, 0.1), (0.5, 0.2), (), u, e)
        fit = armax_fit(y, u, 2, 2, 0, 1)
        ref = arx_fit(y, u, 2, 2, 1)
        for got, want in zip(fit.theta, ref.theta, strict=True):
            close(self, got, want, 1e-10)
        for i in range(4):
            for j in range(4):
                close(self, fit.covariance[i][j], ref.covariance[i][j], 1e-8)
        self.assertEqual(fit.iterations, 1)

    def test_fixed_point_of_the_extended_regression(self) -> None:
        """The estimate solves ``Phi^T e = 0`` with innovations recomputed here."""
        rng = random.Random(3)
        n = 300
        a, b, c = (-0.7,), (0.5, 0.3), (0.4,)
        u = [rng.gauss(0.0, 1.0) for _ in range(n)]
        y = sim_armax(a, b, c, u, [rng.gauss(0.0, 0.3) for _ in range(n)])
        fit = armax_fit(y, u, 1, 2, 1, 1, tolerance=1e-12)
        self.assertIsInstance(fit, ArmaxFit)
        (a1,), (b1, b2), (c1,) = fit.a, fit.b, fit.c
        first = 2  # max(na, delay + nb - 1)
        e = [0.0] * n
        score = [0.0] * 4
        for t in range(first, n):
            e[t] = y[t] + a1 * y[t - 1] - b1 * u[t - 1] - b2 * u[t - 2] - c1 * e[t - 1]
            phi = (-y[t - 1], u[t - 1], u[t - 2], e[t - 1])
            for j in range(4):
                score[j] += phi[j] * e[t]
        scale = math.sqrt(sum(v * v for v in e))
        for j, value in enumerate(score):
            self.assertLess(abs(value), 1e-8 * scale * 10.0, fit.names[j])
        for got, want in zip(fit.residuals, e[first:], strict=True):
            self.assertAlmostEqual(got, want, delta=1e-10)
        close(
            self, fit.residual_variance, sum(v * v for v in e) / (n - first - 4), 1e-12
        )
        self.assertTrue(fit.minimum_phase and fit.stable)
        self.assertEqual(fit.names, ("a1", "b1", "b2", "c1"))
        self.assertEqual(fit.dof, n - first - 4)

    def test_large_sample_recovers_parameters(self) -> None:
        """At ``n = 6000`` every estimate is within 4 standard errors."""
        rng = random.Random(20261202)
        n = 6000
        a, b, c = (-0.7,), (0.5,), (0.5,)
        u = [rng.gauss(0.0, 1.0) for _ in range(n)]
        y = sim_armax(a, b, c, u, [rng.gauss(0.0, 0.3) for _ in range(n)])
        fit = armax_fit(y, u, 1, 1, 1, 1, tolerance=1e-9)
        for est, true, se in zip(
            fit.theta, a + b + c, fit.standard_errors, strict=True
        ):
            self.assertLess(abs(est - true), 4.0 * se)
        # ARX alone is biased for the coloured disturbance
        biased = arx_fit(y, u, 1, 1, 1)
        self.assertGreater(abs(biased.a[0] - a[0]), 5.0 * biased.standard_errors[0])

    def test_coverage_and_standard_error_agree_with_simulation(self) -> None:
        """Seeded coverage of 95 % intervals and the SE against the spread.

        The share of replications whose interval contains the true value is
        compared with 0.95 within 3 MCSE plus 0.02 for the finite-sample t
        convention; the mean reported SE is compared with the empirical SD of
        the estimates.
        """
        rng = random.Random(20261203)
        a, b, c = (-0.7,), (0.5,), (0.5,)
        n, reps = 200, 80
        hits = [0, 0, 0]
        estimates: list[list[float]] = [[], [], []]
        ses: list[list[float]] = [[], [], []]
        for _ in range(reps):
            u = [rng.gauss(0.0, 1.0) for _ in range(n)]
            e = [rng.gauss(0.0, 0.3) for _ in range(n)]
            fit = armax_fit(sim_armax(a, b, c, u, e), u, 1, 1, 1, 1, tolerance=1e-5)
            for k, truth in enumerate(a + b + c):
                lo, hi = fit.intervals(0.95)[k]
                hits[k] += lo <= truth <= hi
                estimates[k].append(fit.theta[k])
                ses[k].append(fit.standard_errors[k])
        mcse = math.sqrt(0.95 * 0.05 / reps)
        for k, count in enumerate(hits):
            self.assertLess(abs(count / reps - 0.95), 3.0 * mcse + 0.02, (k, count))
            mean = sum(estimates[k]) / reps
            sd = math.sqrt(sum((x - mean) ** 2 for x in estimates[k]) / (reps - 1))
            ratio = (sum(ses[k]) / reps) / sd
            # the SD of an SD is about 1 / sqrt(2 (reps - 1)) of itself
            self.assertLess(abs(ratio - 1.0), 4.0 / math.sqrt(2.0 * (reps - 1)), k)

    def test_noise_free_data_refused(self) -> None:
        """Noise-free data carry no innovations: ``c`` is not identifiable."""
        rng = random.Random(7)
        u = [rng.gauss(0.0, 1.0) for _ in range(120)]
        y = sim_armax((-0.7,), (0.5,), (0.4,), u, [0.0] * 120)
        with self.assertRaises(ValueError) as caught:
            armax_fit(y, u, 1, 1, 1, 1)
        self.assertIn("numerically zero", str(caught.exception))
        # without a C polynomial the same data are an exact ARX recovery
        fit = armax_fit(y, u, 1, 1, 0, 1)
        self.assertAlmostEqual(fit.a[0], -0.7, delta=1e-12)
        self.assertAlmostEqual(fit.b[0], 0.5, delta=1e-12)

    def test_non_minimum_phase_refused(self) -> None:
        """A disturbance with a root of ``C`` on or outside the circle is refused."""
        rng = random.Random(1)
        u = [rng.gauss(0.0, 1.0) for _ in range(300)]
        e = [rng.gauss(0.0, 0.3) for _ in range(300)]
        y = sim_armax((-0.7,), (0.5,), (1.0,), u, e)
        with self.assertRaises(ValueError) as caught:
            armax_fit(y, u, 1, 1, 1, 1, tolerance=1e-8, max_iter=100)
        self.assertIn("minimum phase", str(caught.exception))

    def test_non_convergence_refused(self) -> None:
        """A run that does not reach the tolerance is refused, not returned."""
        rng = random.Random(1)
        u = [rng.gauss(0.0, 1.0) for _ in range(300)]
        e = [rng.gauss(0.0, 0.3) for _ in range(300)]
        y = sim_armax((-0.7,), (0.5,), (-1.0,), u, e)
        with self.assertRaises(ValueError) as caught:
            armax_fit(y, u, 1, 1, 1, 1, tolerance=1e-8, max_iter=100)
        self.assertIn("did not converge", str(caught.exception))
        y2 = sim_armax((-0.7,), (0.5,), (0.5,), u, e)
        with self.assertRaises(ValueError):
            armax_fit(y2, u, 1, 1, 1, 1, max_iter=2)

    def test_rank_deficient_and_invalid_input_refused(self) -> None:
        """A constant input, short records and bad arguments are refused."""
        rng = random.Random(5)
        y = [rng.gauss(0.0, 1.0) for _ in range(80)]
        with self.assertRaises(ValueError) as caught:
            armax_fit(y, [1.0] * 80, 1, 2, 1, 1)
        self.assertIn("do not excite", str(caught.exception))
        u = [rng.gauss(0.0, 1.0) for _ in range(80)]
        with self.assertRaises(ValueError):
            armax_fit(y[:5], u[:5], 2, 2, 2, 1)
        with self.assertRaises(ValueError):
            armax_fit(y, u[:70], 1, 1, 1, 1)
        with self.assertRaises(ValueError):
            armax_fit(y, u, 1, 0, 1, 1)
        with self.assertRaises(ValueError):
            armax_fit(y, u, 1, 1, -1, 1)
        with self.assertRaises(ValueError):
            armax_fit(y, u, 1, 1, 1, 1, tolerance=0.0)
        e = [rng.gauss(0.0, 0.3) for _ in range(80)]
        good = sim_armax((-0.5,), (1.0,), (0.3,), u, e)
        fit = armax_fit(good, u, 1, 1, 1, 1, tolerance=1e-6)
        with self.assertRaises(ValueError):
            fit.intervals(0.0)
        for (lo, hi), est in zip(fit.intervals(0.9), fit.theta, strict=True):
            self.assertLess(lo, est)
            self.assertLess(est, hi)


class OutputErrorTests(unittest.TestCase):
    """Gauss-Newton output-error identification."""

    B = (0.5, 0.3)
    F = (-1.2, 0.5)

    def test_noise_free_exact_recovery(self) -> None:
        """Noise-free OE(2, 2) data are recovered to 1e-10 with ``s^2 ~ 0``."""
        rng = random.Random(4)
        u = [rng.gauss(0.0, 1.0) for _ in range(120)]
        fit = output_error_fit(sim_oe(self.B, self.F, u), u, 2, 2, 1)
        self.assertIsInstance(fit, OutputErrorFit)
        for est, true in zip(fit.theta, self.B + self.F, strict=True):
            self.assertAlmostEqual(est, true, delta=1e-10)
        self.assertLess(fit.residual_variance, 1e-24)
        self.assertTrue(fit.stable)
        self.assertEqual(fit.names, ("b1", "b2", "f1", "f2"))
        # a start away from the truth reaches the same minimum
        far = output_error_fit(
            sim_oe(self.B, self.F, u), u, 2, 2, 1, initial=(0.1, 0.1, -0.5, 0.1)
        )
        for est, true in zip(far.theta, self.B + self.F, strict=True):
            self.assertAlmostEqual(est, true, delta=1e-8)

    def test_stationarity_and_covariance_against_finite_differences(self) -> None:
        """The gradient vanishes and ``s^2 (J^T J)^-1`` equals the FD version."""
        rng = random.Random(9)
        n = 200
        u = [rng.gauss(0.0, 1.0) for _ in range(n)]
        y = [w + rng.gauss(0.0, 0.2) for w in sim_oe(self.B, self.F, u)]
        fit = output_error_fit(y, u, 2, 2, 1, tolerance=1e-12)
        theta = list(fit.theta)

        def simulate(par: Sequence[float]) -> list[float]:
            """Return the independent simulation for a parameter vector."""
            return sim_oe(par[:2], par[2:], u)

        base = simulate(theta)
        resid = [yy - ww for yy, ww in zip(y, base, strict=True)]
        jac = []
        for j in range(4):
            h = 1e-6
            up, dn = list(theta), list(theta)
            up[j] += h
            dn[j] -= h
            jac.append(
                [
                    (p - m) / (2 * h)
                    for p, m in zip(simulate(up), simulate(dn), strict=True)
                ]
            )
        scale = math.sqrt(sum(r * r for r in resid))
        for j in range(4):
            grad = sum(jac[j][t] * resid[t] for t in range(n))
            self.assertLess(abs(grad), 1e-6 * scale * math.sqrt(n), j)
        gram = tuple(
            tuple(sum(jac[i][t] * jac[k][t] for t in range(n)) for k in range(4))
            for i in range(4)
        )
        s2 = sum(r * r for r in resid) / (n - 4)
        close(self, fit.residual_variance, s2, 1e-9)
        inv = inverse_spd(gram)
        for i in range(4):
            for k in range(4):
                self.assertAlmostEqual(
                    fit.covariance[i][k], s2 * inv[i][k], delta=1e-5 * s2 * inv[i][i]
                )

    def test_nf_zero_is_linear_least_squares(self) -> None:
        """Without a denominator OE is the FIR least squares of the ARX fit."""
        rng = random.Random(12)
        u = [rng.gauss(0.0, 1.0) for _ in range(100)]
        y = [w + rng.gauss(0.0, 0.1) for w in sim_oe((0.8, -0.4, 0.2), (), u)]
        fit = output_error_fit(y, u, 3, 0, 1, discard=3)
        ref = arx_fit(y, u, 0, 3, 1)
        for got, want in zip(fit.theta, ref.theta, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-9)

    def test_output_error_unbiased_where_arx_is_not(self) -> None:
        """At ``n = 3000`` OE is within 4 SE of the truth and ARX is not."""
        rng = random.Random(20261204)
        n = 3000
        u = [rng.gauss(0.0, 1.0) for _ in range(n)]
        y = [w + rng.gauss(0.0, 0.5) for w in sim_oe(self.B, self.F, u)]
        fit = output_error_fit(y, u, 2, 2, 1, tolerance=1e-9)
        for est, true, se in zip(
            fit.theta, self.B + self.F, fit.standard_errors, strict=True
        ):
            self.assertLess(abs(est - true), 4.0 * se)
        biased = arx_fit(y, u, 2, 2, 1)
        self.assertGreater(
            abs(biased.a[0] - self.F[0]), 5.0 * biased.standard_errors[0]
        )

    def test_coverage_of_intervals(self) -> None:
        """Seeded coverage of the 95 % intervals of OE(2, 2)."""
        rng = random.Random(20261205)
        n, reps = 150, 80
        hits = [0, 0, 0, 0]
        for _ in range(reps):
            u = [rng.gauss(0.0, 1.0) for _ in range(n)]
            y = [w + rng.gauss(0.0, 0.2) for w in sim_oe(self.B, self.F, u)]
            fit = output_error_fit(y, u, 2, 2, 1, tolerance=1e-8)
            for k, truth in enumerate(self.B + self.F):
                lo, hi = fit.intervals(0.95)[k]
                hits[k] += lo <= truth <= hi
        mcse = math.sqrt(0.95 * 0.05 / reps)
        for k, count in enumerate(hits):
            self.assertLess(abs(count / reps - 0.95), 3.0 * mcse + 0.02, (k, count))

    def test_refusals(self) -> None:
        """Rank deficiency, a bad start, non-convergence and bad input."""
        rng = random.Random(6)
        y = [rng.gauss(0.0, 1.0) for _ in range(80)]
        with self.assertRaises(ValueError) as caught:
            output_error_fit(
                y, [1.0] * 80, 2, 1, 1, discard=40, initial=(0.5, 0.2, -0.3)
            )
        self.assertIn("do not excite", str(caught.exception))
        u = [rng.gauss(0.0, 1.0) for _ in range(80)]
        with self.assertRaises(ValueError) as caught:
            output_error_fit(y, u, 1, 1, 1, initial=(0.5, -1.5))
        self.assertIn("not stable", str(caught.exception))
        with self.assertRaises(ValueError):
            output_error_fit(y, u, 1, 1, 1, initial=(0.5,))
        with self.assertRaises(ValueError):
            output_error_fit(y, u[:70], 1, 1, 1)
        with self.assertRaises(ValueError):
            output_error_fit(y, u, 0, 1, 1)
        with self.assertRaises(ValueError):
            output_error_fit(y[:3], u[:3], 2, 2, 1)
        w = sim_oe(self.B, self.F, u)
        noisy = [a + rng.gauss(0.0, 0.5) for a in w]
        with self.assertRaises(ValueError) as caught:
            output_error_fit(
                noisy, u, 2, 2, 1, initial=(0.1, 0.1, -0.5, 0.1), max_iter=1
            )
        self.assertIn("did not converge", str(caught.exception))
        fit = output_error_fit(noisy, u, 2, 2, 1, tolerance=1e-8)
        with self.assertRaises(ValueError):
            fit.intervals(1.0)


def butterworth_sections(
    order: int, fc: float, fs: float
) -> tuple[SecondOrderSection, ...]:
    """Return a bilinear Butterworth low-pass as sections from zpk.

    Args:
        order: Filter order.
        fc: Cutoff in hertz (pre-warped).
        fs: Sample rate in hertz.

    Returns:
        The sections with unit gain at ``z = 1``.

    References:
        [EQ-MEAS-SIG-055]. No mathematical equation is evaluated.

    """
    wc = 2.0 * fs * math.tan(math.pi * fc / fs)
    poles = []
    for k in range(order):
        s = wc * cmath.exp(1j * math.pi * (2 * k + order + 1) / (2 * order))
        poles.append((1.0 + s / (2.0 * fs)) / (1.0 - s / (2.0 * fs)))
    zeros = [-1.0 + 0.0j] * order
    # unit gain at z = 1: gain = prod (1 - p) / prod (1 - z) with z = -1
    prod = 1.0 + 0.0j
    for p in poles:
        prod *= (1.0 - p) / 2.0
    return sections_from_zpk(zeros, poles, prod.real)


def direct_form(
    b: Sequence[float], a: Sequence[float], x: Sequence[float]
) -> list[float]:
    """Run ``sum a_i y_(t-i) = sum b_i x_(t-i)`` with ``a_0 = 1`` from rest.

    Args:
        b: Numerator coefficients.
        a: Denominator coefficients with ``a_0 = 1``.
        x: Input.

    Returns:
        The output.

    References:
        [EQ-MEAS-SIG-054]. No mathematical equation is evaluated.

    """
    y: list[float] = []
    for t in range(len(x)):
        v = sum(b[i] * x[t - i] for i in range(len(b)) if t - i >= 0)
        v -= sum(a[i] * y[t - i] for i in range(1, len(a)) if t - i >= 0)
        y.append(v)
    return y


class CascadeTests(unittest.TestCase):
    """Second-order sections with first-order coefficient uncertainty."""

    FS = 1000.0

    def test_butterworth_magnitude_is_analytic(self) -> None:
        """Orders 5 and 6 equal ``1 / sqrt(1 + (tan / tan)^(2N))`` at 1e-10."""
        fc = 100.0
        freqs = (0.0, 10.0, 50.0, 100.0, 150.0, 300.0, 450.0)
        for order in (5, 6):
            secs = butterworth_sections(order, fc, self.FS)
            self.assertEqual(len(secs), (order + 1) // 2)
            resp = cascade_frequency_response(secs, freqs, self.FS)
            self.assertTrue(resp.stable)
            for f, mag in zip(freqs, resp.magnitude, strict=True):
                ratio = math.tan(math.pi * f / self.FS) / math.tan(
                    math.pi * fc / self.FS
                )
                want = 1.0 / math.sqrt(1.0 + ratio ** (2 * order))
                self.assertAlmostEqual(mag, want, delta=1e-10 * max(want, 1e-3))
            close(self, resp.magnitude[3], 1.0 / math.sqrt(2.0), 1e-10)
            self.assertEqual(resp.magnitude_se, (0.0,) * len(freqs))

    def test_cascade_equals_direct_high_order_evaluation(self) -> None:
        """The cascade response equals the product polynomial ratio at 1e-12."""
        secs = butterworth_sections(6, 120.0, self.FS)
        b, a = cascade_polynomials(secs)
        self.assertEqual((len(b), len(a)), (7, 7))
        self.assertEqual(a[0], 1.0)
        freqs = (5.0, 77.0, 210.0, 333.0)
        resp = cascade_frequency_response(secs, freqs, self.FS)
        for f, h in zip(freqs, resp.response, strict=True):
            zi = cmath.exp(-2j * math.pi * f / self.FS)
            num = sum(c * zi**k for k, c in enumerate(b))
            den = sum(c * zi**k for k, c in enumerate(a))
            self.assertLess(abs(h - num / den), 1e-12 * abs(h))

    def test_time_domain_matches_direct_form_and_response(self) -> None:
        """Section-by-section filtering equals the direct form and ``|H|``."""
        secs = butterworth_sections(6, 120.0, self.FS)
        b, a = cascade_polynomials(secs)
        rng = random.Random(30)
        x = [rng.gauss(0.0, 1.0) for _ in range(200)]
        got = cascade_filter(secs, x)
        want = direct_form(b, a, x)
        for g, w in zip(got, want, strict=True):
            self.assertAlmostEqual(g, w, delta=1e-9)
        # steady-state amplitude of a sinusoid equals |H(f)|
        f = 60.0
        sine = [math.sin(2 * math.pi * f * t / self.FS) for t in range(600)]
        out = cascade_filter(secs, sine)
        amplitude = max(abs(v) for v in out[400:])
        mag = cascade_frequency_response(secs, (f,), self.FS).magnitude[0]
        self.assertAlmostEqual(amplitude, mag, delta=2e-3)

    def test_single_section_matches_second_order_covariance_code(self) -> None:
        """One section reproduces the output of ``iir_filter_covariance``."""
        sec = SecondOrderSection((0.2, 0.4, 0.2), (-0.5, 0.2))
        rng = random.Random(8)
        x = [rng.gauss(0.0, 1.0) for _ in range(40)]
        zero = [[0.0] * 40 for _ in range(40)]
        ref = iir_filter_covariance((0.2, 0.4, 0.2), (1.0, -0.5, 0.2), x, zero)
        for g, w in zip(cascade_filter((sec,), x), ref.output, strict=True):
            self.assertAlmostEqual(g, w, delta=1e-12)
        self.assertEqual(ref.stable, sec.stable)
        self.assertEqual(ref.poles, sec.poles)

    def test_zpk_roundtrip_and_pairing(self) -> None:
        """Sections from zeros, poles and gain reproduce ``gain prod / prod``."""
        zeros = [0.3 + 0.4j, 0.3 - 0.4j, -0.5, 0.9, -1.0]
        poles = [0.5 + 0.6j, 0.5 - 0.6j, 0.2, -0.3, 0.7 + 0.2j, 0.7 - 0.2j]
        secs = sections_from_zpk(zeros, poles, 2.5)
        self.assertEqual(len(secs), 3)
        for f in (0.0, 40.0, 200.0, 499.0):
            zi = cmath.exp(-2j * math.pi * f / self.FS)
            want = 2.5
            for z in zeros:
                want *= 1.0 - z * zi
            for p in poles:
                want /= 1.0 - p * zi
            got = cascade_frequency_response(secs, (f,), self.FS).response[0]
            self.assertLess(abs(got - want), 1e-12 * abs(want))
        with self.assertRaises(ValueError):
            sections_from_zpk([0.1 + 0.2j], [0.5], 1.0)
        with self.assertRaises(ValueError):
            sections_from_zpk([], [0.5 + 0.1j, 0.5 - 0.3j], 1.0)
        with self.assertRaises(ValueError):
            sections_from_zpk([], [0.5], math.nan)

    def test_unstable_cascade_is_flagged_not_repaired(self) -> None:
        """A pole outside the circle is reported and the filter left alone."""
        sec = SecondOrderSection((1.0, 0.0, 0.0), (-2.5, 1.0))  # poles 2, 0.5
        resp = cascade_frequency_response((sec,), (100.0,), self.FS)
        self.assertFalse(resp.stable)
        self.assertIn(2.0, [round(p.real, 12) for p in resp.poles])
        self.assertEqual(cascade_polynomials((sec,))[1], (1.0, -2.5, 1.0))

    def test_derivatives_equal_finite_differences(self) -> None:
        """Unit variance on one coefficient gives ``|d |H| / d theta|`` and phase."""
        secs = butterworth_sections(6, 120.0, self.FS)
        freqs = (30.0, 120.0, 260.0)
        dim = 5 * len(secs)
        base = [list(s.b) + list(s.a) for s in secs]

        def build(values: Sequence[Sequence[float]]) -> tuple[SecondOrderSection, ...]:
            """Return sections from coefficient rows."""
            return tuple(
                SecondOrderSection(tuple(v[:3]), tuple(v[3:]))  # type: ignore[arg-type]
                for v in values
            )

        for i in range(dim):
            cov = [
                [1.0 if r == c == i else 0.0 for c in range(dim)] for r in range(dim)
            ]
            resp = cascade_frequency_response(secs, freqs, self.FS, cov)
            h = 1e-6
            up = [list(r) for r in base]
            dn = [list(r) for r in base]
            up[i // 5][i % 5] += h
            dn[i // 5][i % 5] -= h
            ru = cascade_frequency_response(build(up), freqs, self.FS)
            rd = cascade_frequency_response(build(dn), freqs, self.FS)
            for k in range(len(freqs)):
                dm = (ru.magnitude[k] - rd.magnitude[k]) / (2 * h)
                dp = (ru.phase[k] - rd.phase[k]) / (2 * h)
                self.assertAlmostEqual(
                    resp.magnitude_se[k], abs(dm), delta=1e-5 * (1 + abs(dm))
                )
                self.assertAlmostEqual(
                    resp.phase_se[k], abs(dp), delta=1e-5 * (1 + abs(dp))
                )

    def test_first_order_uncertainty_against_monte_carlo(self) -> None:
        """Magnitude and phase variances and covariance within 4 MCSE."""
        secs = butterworth_sections(6, 120.0, self.FS)
        dim = 5 * len(secs)
        rng = random.Random(20261206)
        base = [list(sec.b) + list(sec.a) for sec in secs]
        scale = [1e-3 * abs(v) for row in base for v in row]
        # a dense, correlated covariance D L L^T D, D = 1e-3 |coefficient|
        low = [
            [
                scale[i] * rng.gauss(0.0, 1.0) / math.sqrt(dim) if j <= i else 0.0
                for j in range(dim)
            ]
            for i in range(dim)
        ]
        cov = [
            [sum(low[i][k] * low[j][k] for k in range(dim)) for j in range(dim)]
            for i in range(dim)
        ]
        freqs = (40.0, 120.0, 250.0)
        theory = cascade_frequency_response(secs, freqs, self.FS, cov)
        self.assertIsInstance(theory, CascadeResponse)
        draws = 4000
        stats = [([], []) for _ in freqs]
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(dim)]
            pert = [sum(low[i][k] * z[k] for k in range(i + 1)) for i in range(dim)]
            drawn = tuple(
                SecondOrderSection(
                    (
                        base[s][0] + pert[5 * s],
                        base[s][1] + pert[5 * s + 1],
                        base[s][2] + pert[5 * s + 2],
                    ),
                    (base[s][3] + pert[5 * s + 3], base[s][4] + pert[5 * s + 4]),
                )
                for s in range(len(secs))
            )
            resp = cascade_frequency_response(drawn, freqs, self.FS)
            for k in range(len(freqs)):
                stats[k][0].append(resp.magnitude[k] - theory.magnitude[k])
                dphase = resp.phase[k] - theory.phase[k]
                stats[k][1].append((dphase + math.pi) % (2 * math.pi) - math.pi)
        for k in range(len(freqs)):
            dm, dp = stats[k]
            vm = sum(v * v for v in dm) / draws
            vp = sum(v * v for v in dp) / draws
            cm = sum(m * p for m, p in zip(dm, dp, strict=True)) / draws
            tvm, tcm, tvp = theory.covariance[k]
            self.assertLess(abs(vm - tvm), 4.0 * tvm * math.sqrt(2.0 / draws), k)
            self.assertLess(abs(vp - tvp), 4.0 * tvp * math.sqrt(2.0 / draws), k)
            self.assertLess(
                abs(cm - tcm), 4.0 * math.sqrt((tvm * tvp + tcm * tcm) / draws), k
            )

    def test_refusals(self) -> None:
        """Invalid sections, frequencies and covariances are refused."""
        secs = butterworth_sections(4, 100.0, self.FS)
        with self.assertRaises(ValueError):
            cascade_frequency_response((), (10.0,), self.FS)
        with self.assertRaises(ValueError):
            cascade_frequency_response(secs, (600.0,), self.FS)
        with self.assertRaises(ValueError):
            cascade_frequency_response(secs, (10.0,), 0.0)
        with self.assertRaises(ValueError):
            cascade_frequency_response(secs, (10.0,), self.FS, [[1.0]])
        bad = [[0.0] * 10 for _ in range(10)]
        bad[0][0] = -1.0
        with self.assertRaises(ValueError):
            cascade_frequency_response(secs, (10.0,), self.FS, bad)
        notch = (SecondOrderSection((1.0, -1.0, 0.0), (0.0, 0.0)),)
        with self.assertRaises(ValueError):
            cascade_frequency_response(
                notch, (0.0,), self.FS, [[0.0] * 5 for _ in range(5)]
            )
        self.assertEqual(
            cascade_frequency_response(notch, (0.0,), self.FS).magnitude, (0.0,)
        )
        pole_on_circle = (SecondOrderSection((1.0, 0.0, 0.0), (-1.0, 0.0)),)
        with self.assertRaises(ValueError):
            cascade_frequency_response(pole_on_circle, (0.0,), self.FS)


if __name__ == "__main__":
    unittest.main()
