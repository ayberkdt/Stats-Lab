"""Tests for the IIR-cascade output covariance and for timing uncertainty.

No roadmap fixture prints a number for these methods, so every expected value
comes from one of four independent routes: a direct-form I recursion written
here (the module under test uses the transposed direct form II), central
differences of that recursion, dense matrix algebra built from the
filter matrices of ``dynamic_calibration`` and the response covariance of
``armax``, and a seeded Monte Carlo statement within a few Monte Carlo
standard errors (MCSE). For timing, the exact Gaussian moments of sinusoids
are recomputed by trapezoid quadrature over the error density, and exact
shifting of periodic band-limited records is compared with the analytic
signal evaluated at shifted times. The simulators are written independently
of the module under test.
"""

from __future__ import annotations

import math
import random
import unittest
from collections.abc import Sequence

from uncertis.measurement import (
    SecondOrderSection,
    Sinusoid,
    cascade_covariance,
    cascade_filter,
    cascade_frequency_response,
    cascade_sensitivity,
    delay_phase_uncertainty,
    filter_matrix,
    iir_filter_covariance,
    jitter_amplitude_factor,
    periodic_shift,
    sinusoid_jitter_mse,
    sinusoid_samples,
    sinusoid_timing_moments,
    spectral_derivative,
    timing_error_moments,
)
from uncertis.numerics.linalg import cholesky, matmul, transpose


def direct_form_one(
    b: Sequence[float], a: Sequence[float], x: Sequence[float]
) -> list[float]:
    """Run one section as the difference equation ``y = b x - a y`` from rest.

    Args:
        b: Numerator ``(b_0, b_1, b_2)``.
        a: Denominator tail ``(a_1, a_2)``.
        x: Input samples.

    Returns:
        The output samples (direct form I, independent of the module).

    References:
        [EQ-MEAS-SIG-080]. No mathematical equation is evaluated.

    """
    y: list[float] = []
    for n in range(len(x)):
        acc = 0.0
        for k in range(3):
            if n - k >= 0:
                acc += b[k] * x[n - k]
        for k in range(2):
            if n - 1 - k >= 0:
                acc -= a[k] * y[n - 1 - k]
        y.append(acc)
    return y


def theta_of(sections: Sequence[SecondOrderSection]) -> list[float]:
    """Return the coefficient vector ``(b_0, b_1, b_2, a_1, a_2, ...)``.

    Args:
        sections: The sections.

    Returns:
        The stacked coefficients.

    References:
        [EQ-MEAS-SIG-080]. No mathematical equation is evaluated.

    """
    return [v for s in sections for v in (*s.b, *s.a)]


def run_theta(theta: Sequence[float], x: Sequence[float]) -> list[float]:
    """Run the cascade whose coefficients are ``theta`` in direct form I.

    Args:
        theta: Stacked coefficients, five per section.
        x: Input samples.

    Returns:
        The output samples.

    References:
        [EQ-MEAS-SIG-080]. No mathematical equation is evaluated.

    """
    signal = list(x)
    for k in range(len(theta) // 5):
        c = theta[5 * k : 5 * k + 5]
        signal = direct_form_one(c[:3], c[3:], signal)
    return signal


SECTIONS = (
    SecondOrderSection(b=(0.3, 0.5, 0.2), a=(-0.9, 0.5)),
    SecondOrderSection(b=(1.0, 0.4, -0.3), a=(-0.5, 0.3)),
    SecondOrderSection(b=(0.7, 0.2, 0.0), a=(-0.4, 0.0)),
)


def record(n: int, seed: int) -> list[float]:
    """Return a seeded input record with a step and noise.

    Args:
        n: Length.
        seed: Seed.

    Returns:
        The samples.

    References:
        [EQ-MEAS-SIG-080]. No mathematical equation is evaluated.

    """
    rng = random.Random(seed)
    return [(1.0 if t >= 3 else 0.0) + rng.gauss(0.0, 0.5) for t in range(n)]


def ar_correlation_covariance(theta: Sequence[float], rel: float, rho: float):
    """Return ``D C D`` with ``sd_i = rel (1 + |theta_i|)`` and ``C_ij = rho^|i-j|``.

    Args:
        theta: Coefficients.
        rel: Relative standard uncertainty.
        rho: Correlation decay.

    Returns:
        The covariance as nested lists.

    References:
        [EQ-MEAS-SIG-081]. No mathematical equation is evaluated.

    """
    sd = [rel * (1.0 + abs(v)) for v in theta]
    p = len(sd)
    return [[sd[i] * sd[j] * rho ** abs(i - j) for j in range(p)] for i in range(p)]


class TestCascadeSensitivity(unittest.TestCase):
    """The output and the Jacobian of an IIR cascade."""

    def test_output_equals_direct_form_and_library_cascade(self) -> None:
        """The output equals the direct-form I recursion and ``cascade_filter``."""
        x = record(40, 1)
        y, _ = cascade_sensitivity(SECTIONS, x)
        ref = run_theta(theta_of(SECTIONS), x)
        lib = cascade_filter(SECTIONS, x)
        scale = max(abs(v) for v in ref)
        for a, b, c in zip(y, ref, lib, strict=True):
            self.assertLessEqual(abs(a - b), 1e-12 * scale)
            self.assertLessEqual(abs(a - c), 1e-12 * scale)

    def test_jacobian_equals_central_differences(self) -> None:
        """Every column of the Jacobian equals a central difference of the recursion."""
        x = record(40, 2)
        theta = theta_of(SECTIONS)
        _, jac = cascade_sensitivity(SECTIONS, x)
        step = 1e-6
        worst = 0.0
        scale = max(abs(v) for row in jac for v in row)
        for p in range(len(theta)):
            up = list(theta)
            dn = list(theta)
            up[p] += step
            dn[p] -= step
            yu = run_theta(up, x)
            yd = run_theta(dn, x)
            for t in range(len(x)):
                fd = (yu[t] - yd[t]) / (2.0 * step)
                worst = max(worst, abs(fd - jac[t][p]))
        self.assertLessEqual(worst, 1e-7 * scale)
        self.assertGreater(scale, 1.0)

    def test_single_section_equals_the_existing_iir_covariance(self) -> None:
        """One section reduces to ``iir_filter_covariance``: both covariance parts."""
        sec = SECTIONS[0]
        x = record(25, 3)
        theta = theta_of([sec])
        u = ar_correlation_covariance(theta, 0.01, 0.4)
        n = len(x)
        sx = [[0.04 * 0.5 ** abs(i - j) for j in range(n)] for i in range(n)]
        ours = cascade_covariance([sec], x, u, signal_covariance=sx)
        theirs = iir_filter_covariance(
            sec.b, (1.0, *sec.a), x, sx, coefficient_covariance=u
        )
        scale = max(abs(v) for row in theirs.covariance for v in row)
        for i in range(n):
            self.assertLessEqual(abs(ours.output[i] - theirs.output[i]), 1e-12)
            for j in range(n):
                self.assertLessEqual(
                    abs(
                        ours.coefficient_covariance[i][j]
                        - theirs.coefficient_covariance[i][j]
                    ),
                    1e-12 * scale,
                )
                self.assertLessEqual(
                    abs(ours.input_covariance[i][j] - theirs.input_covariance[i][j]),
                    1e-12 * scale,
                )

    def test_input_covariance_equals_product_of_filter_matrices(self) -> None:
        """Three sections: ``H S_x H'`` equals the dense section-matrix product."""
        n = 18
        x = record(n, 4)
        sx = [[0.09 * 0.6 ** abs(i - j) for j in range(n)] for i in range(n)]
        res = cascade_covariance(SECTIONS, x, signal_covariance=sx)
        h = filter_matrix(SECTIONS[0].b, (1.0, *SECTIONS[0].a), n)
        for s in SECTIONS[1:]:
            h = matmul(filter_matrix(s.b, (1.0, *s.a), n), h)
        dense = matmul(matmul(h, tuple(map(tuple, sx))), transpose(h))
        scale = max(abs(v) for row in dense for v in row)
        worst = max(
            abs(res.input_covariance[i][j] - dense[i][j])
            for i in range(n)
            for j in range(n)
        )
        self.assertLessEqual(worst, 1e-12 * scale)
        self.assertEqual(
            max(abs(v) for row in res.coefficient_covariance for v in row), 0.0
        )


class TestCascadeCovariance(unittest.TestCase):
    """The coefficient part, the cross-covariance and the joint covariance."""

    def test_zero_uncertainty_gives_zero_covariance(self) -> None:
        """Without or with a zero coefficient covariance every part is exactly zero."""
        x = record(30, 5)
        zeros = [[0.0] * 15 for _ in range(15)]
        for cov in (None, zeros):
            res = cascade_covariance(SECTIONS, x, cov)
            for matrix in (
                res.covariance,
                res.coefficient_covariance,
                res.cross_covariance,
            ):
                self.assertEqual(max(abs(v) for row in matrix for v in row), 0.0)
            self.assertEqual(max(res.standard_uncertainties), 0.0)

    def test_covariance_and_cross_covariance_are_the_dense_products(self) -> None:
        """``J U J'``, ``J U`` and the joint matrix equal dense Jacobian products."""
        x = record(30, 6)
        theta = theta_of(SECTIONS)
        u = ar_correlation_covariance(theta, 0.005, 0.5)
        res = cascade_covariance(SECTIONS, x, u)
        _, jac = cascade_sensitivity(SECTIONS, x)
        ju = matmul(jac, tuple(map(tuple, u)))
        juj = matmul(ju, transpose(jac))
        scale = max(abs(v) for row in juj for v in row)
        n, p = len(x), 15
        for i in range(n):
            for j in range(n):
                self.assertLessEqual(
                    abs(res.covariance[i][j] - juj[i][j]), 1e-12 * scale
                )
            for k in range(p):
                self.assertLessEqual(
                    abs(res.cross_covariance[i][k] - ju[i][k]), 1e-12 * scale
                )
        joint = res.joint_covariance()
        self.assertEqual(len(joint), n + p)
        for i in range(n + p):
            self.assertEqual(len(joint[i]), n + p)
            for j in range(n + p):
                self.assertLessEqual(abs(joint[i][j] - joint[j][i]), 1e-12 * scale)
        for i in range(p):
            for j in range(p):
                self.assertEqual(joint[n + i][n + j], u[i][j])
        # Joint matrix is positive semidefinite: a Cholesky factor of the
        # matrix plus a tiny ridge exists.
        ridge = [
            [joint[i][j] + (1e-10 * scale if i == j else 0.0) for j in range(n + p)]
            for i in range(n + p)
        ]
        cholesky(tuple(map(tuple, ridge)))

    def test_steady_state_equals_the_frequency_response_covariance(self) -> None:
        """For a sinusoid the output variance equals the armax response covariance."""
        fs, f = 8.0, 1.0
        omega = 2.0 * math.pi * f / fs
        n = 300
        x = [math.sin(omega * t) for t in range(n)]
        theta = theta_of(SECTIONS)
        u = ar_correlation_covariance(theta, 0.01, 0.3)
        res = cascade_covariance(SECTIONS, x, u)
        resp = cascade_frequency_response(SECTIONS, [f], fs, u)
        vm, cmp, vp = resp.covariance[0]
        mag, phase = resp.magnitude[0], resp.phase[0]
        for t in range(n - 16, n):
            arg = omega * t + phase
            want = (
                math.sin(arg) ** 2 * vm
                + (mag * math.cos(arg)) ** 2 * vp
                + 2.0 * math.sin(arg) * mag * math.cos(arg) * cmp
            )
            self.assertLessEqual(
                abs(res.covariance[t][t] - want), 1e-9 * (want + 1e-300)
            )
            # The output itself is the steady-state sinusoid.
            self.assertLessEqual(abs(res.output[t] - mag * math.sin(arg)), 1e-9)

    def test_monte_carlo_of_the_coefficients_for_small_uncertainty(self) -> None:
        """Seeded coefficient draws reproduce variances and cross-covariances."""
        x = record(40, 7)
        theta = theta_of(SECTIONS)
        u = ar_correlation_covariance(theta, 1e-3, 0.4)
        res = cascade_covariance(SECTIONS, x, u)
        lower = cholesky(tuple(map(tuple, u)))
        rng = random.Random(20261203)
        draws = 8000
        ys: list[list[float]] = []
        ths: list[list[float]] = []
        for _ in range(draws):
            z = [rng.gauss(0.0, 1.0) for _ in range(15)]
            th = [
                theta[i] + sum(lower[i][k] * z[k] for k in range(i + 1))
                for i in range(15)
            ]
            ths.append(th)
            ys.append(run_theta(th, x))
        zs: list[float] = []
        for t in (5, 20, 39):
            col = [row[t] for row in ys]
            mean = sum(col) / draws
            dev = [v - mean for v in col]
            var = sum(d * d for d in dev) / (draws - 1)
            m4 = sum(d**4 for d in dev) / draws
            mcse = math.sqrt(max(m4 - var * var, 0.0) / draws)
            zs.append((var - res.covariance[t][t]) / mcse)
            for p in (0, 4, 7, 11, 14):
                tcol = [row[p] for row in ths]
                tmean = sum(tcol) / draws
                prod = [
                    (a - mean) * (b - tmean) for a, b in zip(col, tcol, strict=True)
                ]
                cov = sum(prod) / (draws - 1)
                pm = sum(prod) / draws
                se = math.sqrt(sum((v - pm) ** 2 for v in prod) / draws / draws)
                zs.append((cov - res.cross_covariance[t][p]) / se)
        self.assertLess(max(abs(z) for z in zs), 4.0)
        # The variances are not negligible against the output scale.
        self.assertGreater(res.covariance[20][20], 1e-7)

    def test_refusals(self) -> None:
        """Bad sections, shapes, symmetry and record sizes are refused."""
        x = record(10, 8)
        with self.assertRaises(ValueError):
            cascade_covariance([], x)
        with self.assertRaises(ValueError):
            cascade_covariance(SECTIONS, x, [[0.0] * 3] * 3)
        bad = [[0.0] * 15 for _ in range(15)]
        bad[0][1] = 1.0
        with self.assertRaises(ValueError):
            cascade_covariance(SECTIONS, x, bad)
        neg = [[0.0] * 15 for _ in range(15)]
        neg[2][2] = -1.0
        with self.assertRaises(ValueError):
            cascade_covariance(SECTIONS, x, neg)
        with self.assertRaises(ValueError):
            cascade_covariance(SECTIONS, x, max_samples=5)
        with self.assertRaises(ValueError):
            cascade_sensitivity(SECTIONS, [])
        with self.assertRaises(ValueError):
            cascade_covariance(SECTIONS, x, signal_covariance=[[1.0]])

    def test_stable_flag(self) -> None:
        """An unstable section is flagged and the covariance is still returned."""
        unstable = SecondOrderSection(b=(1.0, 0.0, 0.0), a=(-1.2, 0.0))
        res = cascade_covariance([unstable], record(8, 9))
        self.assertFalse(res.stable)
        self.assertTrue(cascade_covariance(SECTIONS, record(8, 9)).stable)


def trapezoid_expect(func, sd: float) -> float:
    """Return ``E func(e)`` for ``e ~ N(0, sd^2)`` by the trapezoid rule.

    Args:
        func: Function of the error.
        sd: Standard deviation, positive.

    Returns:
        The expectation over ``+-12 sd`` with 4801 nodes.

    References:
        [EQ-MEAS-SIG-083]. No mathematical equation is evaluated.

    """
    n = 4800
    h = 24.0 * sd / n
    total = 0.0
    for i in range(n + 1):
        e = -12.0 * sd + i * h
        w = math.exp(-0.5 * (e / sd) ** 2) / (sd * math.sqrt(2.0 * math.pi))
        total += func(e) * w * (0.5 if i in (0, n) else 1.0)
    return total * h


COMPONENTS = (
    Sinusoid(1.0, 2.0, 0.3),
    Sinusoid(0.5, 5.0, -1.1),
    Sinusoid(0.8, 0.7, 2.0),
)


def signal_at(t: float) -> float:
    """Return the analytic test signal at ``t``.

    Args:
        t: Time.

    Returns:
        ``sum A sin(omega t + phi)``.

    References:
        [EQ-MEAS-SIG-083]. No mathematical equation is evaluated.

    """
    return sum(c.amplitude * math.sin(c.omega * t + c.phase) for c in COMPONENTS)


class TestExactSinusoidMoments(unittest.TestCase):
    """The exact Gaussian moments of a sum of sinusoids."""

    TIMES = (0.0, 0.4, 1.1, 2.3)

    def test_samples_and_derivatives_are_analytic(self) -> None:
        """Derivatives of orders 0 to 3 equal the analytic formulas at 1e-12."""
        for order in range(4):
            got = sinusoid_samples(COMPONENTS, self.TIMES, order)
            for t, g in zip(self.TIMES, got, strict=True):
                want = 0.0
                for c in COMPONENTS:
                    arg = c.omega * t + c.phase
                    base = (
                        math.sin(arg),
                        math.cos(arg),
                        -math.sin(arg),
                        -math.cos(arg),
                    )[order]
                    want += c.amplitude * c.omega**order * base
                self.assertLessEqual(abs(g - want), 1e-12 * max(1.0, abs(want)))
        with self.assertRaises(ValueError):
            sinusoid_samples(COMPONENTS, self.TIMES, 4)

    def test_moments_equal_quadrature_over_the_error_density(self) -> None:
        """Mean, covariance and covariance with the error equal trapezoid quadrature."""
        sd = 0.15
        res = sinusoid_timing_moments(COMPONENTS, self.TIMES, sd, correlation="common")
        n = len(self.TIMES)
        mean = [
            trapezoid_expect(lambda e, t=t: signal_at(t + e), sd) for t in self.TIMES
        ]
        for i, t in enumerate(self.TIMES):
            self.assertLessEqual(abs(res.bias[i] - (mean[i] - signal_at(t))), 1e-11)
            cross = trapezoid_expect(lambda e, t=t: e * signal_at(t + e), sd)
            self.assertLessEqual(abs(res.error_covariance[i] - cross), 1e-11)
            for j, s in enumerate(self.TIMES):
                second = trapezoid_expect(
                    lambda e, t=t, s=s: signal_at(t + e) * signal_at(s + e), sd
                )
                self.assertLessEqual(
                    abs(res.covariance[i][j] - (second - mean[i] * mean[j])), 1e-10
                )
        indep = sinusoid_timing_moments(COMPONENTS, self.TIMES, sd)
        for i in range(n):
            for j in range(n):
                want = res.covariance[i][i] if i == j else 0.0
                self.assertEqual(indep.covariance[i][j], want)
        self.assertEqual(res.order, 0)
        self.assertEqual(res.variance, tuple(res.covariance[i][i] for i in range(n)))

    def test_zero_timing_error_gives_no_effect(self) -> None:
        """A zero standard deviation gives zero bias, covariance and cross term."""
        res = sinusoid_timing_moments(COMPONENTS, self.TIMES, 0.0, correlation="common")
        self.assertEqual(max(abs(v) for v in res.bias), 0.0)
        self.assertEqual(max(abs(v) for r in res.covariance for v in r), 0.0)
        self.assertEqual(max(abs(v) for v in res.error_covariance), 0.0)

    def test_single_sinusoid_closed_form_and_stability_at_small_sd(self) -> None:
        """The variance equals the hand-expanded exact form and keeps its digits."""
        for sd in (0.3, 1e-3):
            t = 0.9
            th = t
            res = sinusoid_timing_moments([Sinusoid(1.0, 1.0, 0.0)], [t], sd)
            s2 = sd * sd
            want = (
                0.5
                - 0.5 * math.cos(2 * th) * math.exp(-2 * s2)
                - math.exp(-s2) * math.sin(th) ** 2
            )
            self.assertLessEqual(
                abs(res.variance[0] - want), 1e-15 if sd > 0.1 else 1e-12 * s2 + 1e-15
            )
        # Small-sd leading term sigma^2 cos^2 t with the sigma^4 correction.
        sd = 1e-3
        s2 = sd * sd
        res = sinusoid_timing_moments([Sinusoid(1.0, 1.0, 0.0)], [0.9], sd)
        lead = s2 * math.cos(0.9) ** 2 + s2 * s2 * (1.5 * math.sin(0.9) ** 2 - 1.0)
        self.assertLessEqual(abs(res.variance[0] - lead), 1e-6 * s2 * s2 * 1e-0 + 1e-18)

    def test_phase_average_equals_the_existing_jitter_mse(self) -> None:
        """Phase-averaged variance plus squared bias equals ``sinusoid_jitter_mse``."""
        amp, omega, sd = 1.7, 3.0, 0.2
        phases = 64
        total = 0.0
        for k in range(phases):
            phi = 2.0 * math.pi * k / phases
            m = sinusoid_timing_moments([Sinusoid(amp, omega, phi)], [0.0], sd)
            total += m.variance[0] + m.bias[0] ** 2
        want = sinusoid_jitter_mse(amp, omega, sd)
        self.assertLessEqual(abs(total / phases - want), 1e-12 * want)

    def test_amplitude_factor_and_phase_uncertainty(self) -> None:
        """The attenuation factor equals the mean ratio; delay phase is ``omega u``."""
        self.assertLessEqual(
            abs(jitter_amplitude_factor(3.0, 0.2) - math.exp(-0.5 * 0.36)), 1e-15
        )
        self.assertEqual(jitter_amplitude_factor(3.0, 0.0), 1.0)
        res = sinusoid_timing_moments([Sinusoid(2.0, 3.0, 0.4)], [0.0, 0.5], 0.2)
        factor = jitter_amplitude_factor(3.0, 0.2)
        for i, t in enumerate((0.0, 0.5)):
            self.assertLessEqual(
                abs(res.bias[i] - (factor - 1.0) * 2.0 * math.sin(3.0 * t + 0.4)),
                1e-14,
            )
        self.assertEqual(delay_phase_uncertainty(-3.0, 0.2), 0.6000000000000001)
        with self.assertRaises(ValueError):
            delay_phase_uncertainty(1.0, -0.1)

    def test_phase_of_a_sine_fit_has_sd_omega_u(self) -> None:
        """A delay with first-order covariance gives a fitted phase sd ``omega u``."""
        omega, amp, phi, u = 2.0 * math.pi * 3.0 / 64.0, 1.3, 0.7, 0.4
        n = 64
        t = [float(k) for k in range(n)]
        d1 = sinusoid_samples([Sinusoid(amp, omega, phi)], t, 1)
        mom = timing_error_moments([d1], u, correlation="common", order=1)
        a, b = amp * math.cos(phi), amp * math.sin(phi)
        g = [
            (2.0 / n) * (a * math.cos(omega * tt) - b * math.sin(omega * tt)) / amp**2
            for tt in t
        ]
        var = sum(
            g[i] * mom.covariance[i][j] * g[j] for i in range(n) for j in range(n)
        )
        self.assertLessEqual(
            abs(math.sqrt(var) - delay_phase_uncertainty(omega, u)), 1e-12 * omega * u
        )


class TestFirstAndSecondOrder(unittest.TestCase):
    """Derivative-based moments against the exact ones."""

    TIMES = (0.0, 0.4, 1.1, 2.3)

    def derivs(self) -> list[tuple[float, ...]]:
        """Return the first three derivatives of the test signal at the times.

        Returns:
            ``[x', x'', x''']``.

        References:
            [EQ-MEAS-SIG-082]. No mathematical equation is evaluated.

        """
        return [sinusoid_samples(COMPONENTS, self.TIMES, k) for k in (1, 2, 3)]

    def test_second_order_equals_the_hand_expansion(self) -> None:
        """For one unit sinusoid the s^2 and s^4 terms equal the hand-derived series."""
        t, sd = 0.9, 0.05
        d = [sinusoid_samples([Sinusoid(1.0, 1.0, 0.0)], [t], k) for k in (1, 2, 3)]
        m = timing_error_moments(d, sd, order=2)
        s2 = sd * sd
        self.assertLessEqual(
            abs(
                m.variance[0]
                - (s2 * math.cos(t) ** 2 + s2 * s2 * (1.5 * math.sin(t) ** 2 - 1.0))
            ),
            1e-18,
        )
        self.assertLessEqual(abs(m.bias[0] - (-0.5 * s2 * math.sin(t))), 1e-18)
        self.assertLessEqual(
            abs(
                m.error_covariance[0] - (s2 * math.cos(t) - 0.5 * s2 * s2 * math.cos(t))
            ),
            1e-18,
        )

    def test_truncation_error_orders(self) -> None:
        """Errors against the exact moments fall by 4, 16, 16 and 64 per halving."""
        d = self.derivs()
        sd0 = 0.04

        def errors(sd: float) -> tuple[float, float, float, float]:
            """Return (bias o1, bias o2, variance o1, variance o2) errors.

            Args:
                sd: Standard deviation.

            Returns:
                The four worst absolute errors over the times.

            References:
                [EQ-MEAS-SIG-082]. No mathematical equation is evaluated.

            """
            ex = sinusoid_timing_moments(COMPONENTS, self.TIMES, sd)
            m1 = timing_error_moments(d, sd, order=1)
            m2 = timing_error_moments(d, sd, order=2)
            idx = range(len(self.TIMES))
            return (
                max(abs(m1.bias[i] - ex.bias[i]) for i in idx),
                max(abs(m2.bias[i] - ex.bias[i]) for i in idx),
                max(abs(m1.variance[i] - ex.variance[i]) for i in idx),
                max(abs(m2.variance[i] - ex.variance[i]) for i in idx),
            )

        coarse, fine = errors(sd0), errors(sd0 / 2.0)
        for got, want in zip(
            (c / f for c, f in zip(coarse, fine, strict=True)),
            (4.0, 16.0, 16.0, 64.0),
            strict=True,
        ):
            self.assertLess(abs(got / want - 1.0), 0.12)
        self.assertLess(coarse[1], coarse[0])
        self.assertLess(coarse[3], coarse[2])

    def test_common_covariance_second_order_against_exact(self) -> None:
        """The off-diagonal terms of a common error also converge at ``sd^6``."""
        d = self.derivs()

        def worst(sd: float) -> float:
            """Return the worst entrywise error of the second-order covariance.

            Args:
                sd: Standard deviation.

            Returns:
                The largest absolute difference to the exact covariance.

            References:
                [EQ-MEAS-SIG-082]. No mathematical equation is evaluated.

            """
            ex = sinusoid_timing_moments(
                COMPONENTS, self.TIMES, sd, correlation="common"
            )
            m2 = timing_error_moments(d, sd, correlation="common", order=2)
            return max(
                abs(m2.covariance[i][j] - ex.covariance[i][j])
                for i in range(4)
                for j in range(4)
            )

        ratio = worst(0.04) / worst(0.02)
        self.assertLess(abs(ratio / 64.0 - 1.0), 0.12)

    def test_first_order_covariance_is_rank_one_for_a_common_error(self) -> None:
        """First order gives ``s^2 x' x'^T`` for a delay and its diagonal for jitter."""
        d1 = self.derivs()[0]
        common = timing_error_moments([d1], 0.1, correlation="common")
        indep = timing_error_moments([d1], 0.1)
        for i in range(4):
            for j in range(4):
                self.assertLessEqual(
                    abs(common.covariance[i][j] - 0.01 * d1[i] * d1[j]), 1e-15
                )
                self.assertEqual(
                    indep.covariance[i][j], common.covariance[i][j] if i == j else 0.0
                )
        self.assertEqual(common.bias, (0.0, 0.0, 0.0, 0.0))

    def test_refusals(self) -> None:
        """Wrong order, correlation, sd and shapes are refused."""
        d = self.derivs()
        with self.assertRaises(ValueError):
            timing_error_moments(d, 0.1, order=3)
        with self.assertRaises(ValueError):
            timing_error_moments(d[:2], 0.1, order=2)
        with self.assertRaises(ValueError):
            timing_error_moments(d, 0.1, correlation="mixed")
        with self.assertRaises(ValueError):
            timing_error_moments(d, -0.1)
        with self.assertRaises(ValueError):
            timing_error_moments([d[0], d[1][:2], d[2]], 0.1, order=2)
        with self.assertRaises(ValueError):
            timing_error_moments([()], 0.1)
        with self.assertRaises(ValueError):
            sinusoid_timing_moments(COMPONENTS, self.TIMES, 0.1, correlation="x")


class TestPeriodicShift(unittest.TestCase):
    """Exact shifting and spectral differentiation of band-limited records."""

    def band_limited(self, n: int, dt: float) -> tuple[list[float], list[Sinusoid]]:
        """Return samples of a signal with 1, 3 and 7 cycles in the record.

        Args:
            n: Record length.
            dt: Sample spacing.

        Returns:
            The samples and the components.

        References:
            [EQ-MEAS-SIG-084]. No mathematical equation is evaluated.

        """
        period = n * dt
        comps = [
            Sinusoid(1.0, 2.0 * math.pi * 1 / period, 0.3),
            Sinusoid(0.6, 2.0 * math.pi * 3 / period, -0.9),
            Sinusoid(0.4, 2.0 * math.pi * 7 / period, 1.7),
        ]
        times = [k * dt for k in range(n)]
        return list(sinusoid_samples(comps, times, 0)), comps

    def test_shift_equals_the_signal_at_shifted_times(self) -> None:
        """Shifted records of 32 and 30 samples equal the analytic signal at 1e-12."""
        for n in (32, 30):
            dt = 0.05
            x, comps = self.band_limited(n, dt)
            for shift in (0.37, -1.6, 5.0, 12.25):
                got = periodic_shift(x, shift)
                want = sinusoid_samples(comps, [(k + shift) * dt for k in range(n)], 0)
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(got, want, strict=True)), 1e-12
                )

    def test_shifts_compose_and_zero_is_identity(self) -> None:
        """Shifting by a then b equals shifting by a + b; zero returns the record."""
        x, _ = self.band_limited(32, 0.05)
        once = periodic_shift(periodic_shift(x, 0.3), 0.45)
        direct = periodic_shift(x, 0.75)
        self.assertLessEqual(
            max(abs(a - b) for a, b in zip(once, direct, strict=True)), 1e-12
        )
        same = periodic_shift(x, 0.0)
        self.assertLessEqual(
            max(abs(a - b) for a, b in zip(same, x, strict=True)), 1e-13
        )

    def test_spectral_derivatives_are_analytic(self) -> None:
        """Orders 1 to 3 equal the analytic derivatives at 1e-10 of their scale."""
        for n in (32, 30):
            dt = 0.05
            x, comps = self.band_limited(n, dt)
            times = [k * dt for k in range(n)]
            for order in (1, 2, 3):
                got = spectral_derivative(x, dt, order)
                want = sinusoid_samples(comps, times, order)
                scale = max(abs(v) for v in want)
                self.assertLessEqual(
                    max(abs(a - b) for a, b in zip(got, want, strict=True)),
                    1e-10 * scale,
                )

    def test_taylor_remainder_bound_of_the_first_order_effect(self) -> None:
        """Exact shifting differs from the Taylor polynomial by at most ``e^3 M3/6``."""
        n, dt = 32, 0.05
        x, comps = self.band_limited(n, dt)
        d1 = spectral_derivative(x, dt, 1)
        d2 = spectral_derivative(x, dt, 2)
        # Rigorous bound on |x'''| over the whole line, not only at samples.
        bound3 = sum(c.amplitude * c.omega**3 for c in comps)
        errors = []
        for e in (0.02, 0.01):
            shifted = periodic_shift(x, e / dt)
            first = max(abs(shifted[k] - x[k] - e * d1[k]) for k in range(n))
            second = max(
                abs(shifted[k] - x[k] - e * d1[k] - 0.5 * e * e * d2[k])
                for k in range(n)
            )
            self.assertLessEqual(second, e**3 / 6.0 * bound3 * (1.0 + 1e-9) + 1e-14)
            self.assertLessEqual(
                first,
                0.5 * e * e * max(abs(v) for v in d2) * 1.05 + e**3 / 6.0 * bound3,
            )
            errors.append((first, second))
        # First-order error falls by 4, second-order error by 8 per halving.
        self.assertLess(abs(errors[0][0] / errors[1][0] / 4.0 - 1.0), 0.1)
        self.assertLess(abs(errors[0][1] / errors[1][1] / 8.0 - 1.0), 0.15)

    def test_nyquist_content_and_bad_arguments_are_refused(self) -> None:
        """An alternating record, a short record and bad scalars are refused."""
        with self.assertRaises(ValueError):
            periodic_shift([1.0, -1.0, 1.0, -1.0], 0.2)
        with self.assertRaises(ValueError):
            spectral_derivative([1.0, -1.0, 1.0, -1.0], 1.0)
        with self.assertRaises(ValueError):
            periodic_shift([1.0], 0.2)
        x, _ = self.band_limited(16, 0.1)
        with self.assertRaises(ValueError):
            spectral_derivative(x, 0.0)
        with self.assertRaises(ValueError):
            spectral_derivative(x, 0.1, order=0)
        with self.assertRaises(ValueError):
            periodic_shift(x, float("nan"))


def mcse_z(samples: Sequence[float], want: float) -> float:
    """Return the z value of a sample mean against ``want``.

    Args:
        samples: Draws.
        want: Hypothesised mean.

    Returns:
        ``(mean - want) / (sd / sqrt(M))``.

    References:
        [EQ-MEAS-SIG-083]. No mathematical equation is evaluated.

    """
    m = len(samples)
    mean = sum(samples) / m
    sd = math.sqrt(sum((v - mean) ** 2 for v in samples) / (m - 1))
    return (mean - want) / (sd / math.sqrt(m))


class TestTimingSimulation(unittest.TestCase):
    """Seeded simulation with exact shifts against the moment formulas."""

    def test_common_delay_by_exact_shifting(self) -> None:
        """Records shifted by Gaussian delays have the exact mean and covariances."""
        n, dt, u = 16, 0.1, 0.01
        period = n * dt
        comps = [
            Sinusoid(1.0, 2.0 * math.pi * 1 / period, 0.3),
            Sinusoid(0.5, 2.0 * math.pi * 3 / period, -0.9),
        ]
        times = [k * dt for k in range(n)]
        x = list(sinusoid_samples(comps, times, 0))
        exact = sinusoid_timing_moments(comps, times, u, correlation="common")
        d = [spectral_derivative(x, dt, k) for k in (1, 2, 3)]
        second = timing_error_moments(d, u, correlation="common", order=2)
        # The derivative-based second-order covariance is close to the exact one.
        top = max(abs(v) for r in exact.covariance for v in r)
        diff = max(
            abs(second.covariance[i][j] - exact.covariance[i][j])
            for i in range(n)
            for j in range(n)
        )
        self.assertLess(diff, 2e-3 * top)
        rng = random.Random(20261203)
        draws = 3000
        errs = [rng.gauss(0.0, u) for _ in range(draws)]
        records = [periodic_shift(x, e / dt) for e in errs]
        zs = []
        for i in (0, 5, 11):
            col = [r[i] for r in records]
            zs.append(mcse_z(col, x[i] + exact.bias[i]))
            zs.append(
                mcse_z(
                    [e * c for e, c in zip(errs, col, strict=True)],
                    exact.error_covariance[i],
                )
            )
            for j in (0, 3, 9):
                mi = x[i] + exact.bias[i]
                mj = x[j] + exact.bias[j]
                prod = [(r[i] - mi) * (r[j] - mj) for r in records]
                zs.append(mcse_z(prod, exact.covariance[i][j]))
        self.assertLess(max(abs(z) for z in zs), 4.0)

    def test_independent_jitter_by_exact_shifting(self) -> None:
        """Per-sample jitter has the exact variance, bias and zero cross-covariance."""
        n, dt, sd = 16, 0.1, 0.06
        period = n * dt
        comps = [
            Sinusoid(1.0, 2.0 * math.pi * 2 / period, 0.2),
            Sinusoid(0.7, 2.0 * math.pi * 5 / period, 1.0),
        ]
        times = [k * dt for k in range(n)]
        x = list(sinusoid_samples(comps, times, 0))
        exact = sinusoid_timing_moments(comps, times, sd)
        rng = random.Random(7)
        draws = 2000
        picked = (1, 6, 13)
        samples: dict[int, list[float]] = {i: [] for i in picked}
        errors: dict[int, list[float]] = {i: [] for i in picked}
        for _ in range(draws):
            for i in picked:
                e = rng.gauss(0.0, sd)
                samples[i].append(periodic_shift(x, e / dt)[i])
                errors[i].append(e)
        zs = []
        for i in picked:
            col = samples[i]
            mean = x[i] + exact.bias[i]
            zs.append(mcse_z(col, mean))
            zs.append(mcse_z([(v - mean) ** 2 for v in col], exact.variance[i]))
            zs.append(
                mcse_z(
                    [e * v for e, v in zip(errors[i], col, strict=True)],
                    exact.error_covariance[i],
                )
            )
        self.assertLess(max(abs(z) for z in zs), 4.0)
        # Attenuation: the factor is below one for the first component.
        factor = jitter_amplitude_factor(comps[0].omega, sd)
        self.assertLess(factor, 1.0)

    def test_sine_fit_coefficients_are_attenuated_by_the_factor(self) -> None:
        """Least-squares sine coefficients shrink by the attenuation factor."""
        n, cycles, amp, phi, sd = 64, 5, 1.0, 0.6, 0.25
        omega = 2.0 * math.pi * cycles / n
        factor = jitter_amplitude_factor(omega, sd)
        rng = random.Random(11)
        draws = 2000
        a_hat: list[float] = []
        b_hat: list[float] = []
        for _ in range(draws):
            y = [
                amp * math.sin(omega * (k + rng.gauss(0.0, sd)) + phi) for k in range(n)
            ]
            a_hat.append(2.0 / n * sum(y[k] * math.sin(omega * k) for k in range(n)))
            b_hat.append(2.0 / n * sum(y[k] * math.cos(omega * k) for k in range(n)))
        self.assertLess(abs(mcse_z(a_hat, factor * amp * math.cos(phi))), 4.0)
        self.assertLess(abs(mcse_z(b_hat, factor * amp * math.sin(phi))), 4.0)
        # Without attenuation the same means would be rejected at this sample size.
        self.assertGreater(abs(mcse_z(a_hat, amp * math.cos(phi))), 4.0)


if __name__ == "__main__":
    unittest.main()
