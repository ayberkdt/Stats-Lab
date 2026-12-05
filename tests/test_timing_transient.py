"""Tests for the timing effect on fitted step responses and for delay estimation.

No roadmap fixture prints values for these methods, so no ``FX-`` identifier is
used. Every expected number is recomputed by a different route: closed forms
coded again here, an independent Runge-Kutta integration of the second-order
equation, exact shifting of the test signals followed by a refit, dense finite
differences of the fitted parameters in the sampling times, Gauss-Hermite
quadrature over the delay density, brute-force circular cross-correlation and
the exact Fourier shift. Seeded simulations are only compared within a few
Monte Carlo standard errors.

References:
    [EQ-MEAS-SIG-110], [EQ-MEAS-SIG-111], [EQ-MEAS-SIG-112],
    [EQ-MEAS-SIG-113], [EQ-MEAS-SIG-114].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    delay_gain_effect,
    estimate_delay,
    fit_step_response,
    fitted_gain,
    periodic_shift,
    spectral_derivative,
    step_response,
    step_response_sensitivities,
    step_timing_effect,
)
from uncertis.measurement.dynamics.timing_transient import band_limited_correlation
from uncertis.uq.modeling.inputs import gauss_hermite

FIRST = ("first_order", (2.0, 0.05), 1.5)
SECOND = ("second_order", (1.5, 40.0, 0.3), 1.2)
T1 = tuple(0.01 * i for i in range(1, 31))
T2 = tuple(0.006 * i for i in range(1, 41))
T1_SMALL = tuple(0.025 * i for i in range(1, 13))
T2_SMALL = tuple(0.015 * i for i in range(1, 13))


def refit(
    kind: str,
    times: tuple[float, ...],
    theta: tuple[float, ...],
    step: float,
    shifts: list[float],
) -> tuple[float, ...]:
    """Return the parameters fitted to the response sampled at ``t + shift``.

    Args:
        kind: Response kind.
        times: Nominal times.
        theta: True parameters (also the starting point).
        step: Step amplitude.
        shifts: One timing error per sample.

    Returns:
        The fitted parameters (an exact shift of the test signal).

    References:
        [EQ-MEAS-SIG-111]. No mathematical equation is evaluated.

    """
    shifted = [t + e for t, e in zip(times, shifts, strict=True)]
    y = step_response(kind, shifted, theta, step=step)
    return fit_step_response(kind, times, y, theta, step=step).theta


def moments(values: list[float]) -> tuple[float, float, float, float]:
    """Return the mean, its standard error, the variance and its standard error.

    Args:
        values: A sample.

    Returns:
        ``(mean, se_mean, variance, se_variance)`` with the standard error of
        the variance from the fourth central moment.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(values)
    m = math.fsum(values) / n
    v = math.fsum((a - m) ** 2 for a in values) / (n - 1)
    m4 = math.fsum((a - m) ** 4 for a in values) / n
    return m, math.sqrt(v / n), v, math.sqrt(max(m4 - v * v, 0.0) / n)


def rk4_second_order(
    gain: float, omega: float, zeta: float, step: float, count: int, per: int, h: float
) -> list[float]:
    """Return the step response of ``y'' + 2 zeta w y' + w^2 y = w^2 g u``.

    Args:
        gain: Static gain.
        omega: Natural frequency.
        zeta: Damping ratio.
        step: Step amplitude.
        count: Number of output samples after time zero.
        per: Runge-Kutta steps between output samples.
        h: Runge-Kutta step.

    Returns:
        The samples at ``h * per * i`` for ``i = 1 .. count``.

    References:
        [EQ-MEAS-SIG-110]. No mathematical equation is evaluated.

    """

    def rhs(y: float, v: float) -> tuple[float, float]:
        """Return the derivative of the state ``(y, y')``.

        Args:
            y: Output.
            v: Output rate.

        Returns:
            ``(y', y'')``.

        References:
            [EQ-MEAS-SIG-110]. No mathematical equation is evaluated.

        """
        return v, omega * omega * (gain * step - y) - 2.0 * zeta * omega * v

    y = v = 0.0
    out = []
    for _ in range(count):
        for _ in range(per):
            k1 = rhs(y, v)
            k2 = rhs(y + 0.5 * h * k1[0], v + 0.5 * h * k1[1])
            k3 = rhs(y + 0.5 * h * k2[0], v + 0.5 * h * k2[1])
            k4 = rhs(y + h * k3[0], v + h * k3[1])
            y += h * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0
            v += h * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0
        out.append(y)
    return out


class StepResponseTests(unittest.TestCase):
    """The responses, their derivatives and the least-squares fit."""

    def test_first_order_closed_form(self) -> None:
        """The first-order response is ``u g (1 - exp(-t / tau))``."""
        kind, th, u = FIRST
        got = step_response(kind, T1, th, step=u)
        for t, v in zip(T1, got, strict=True):
            self.assertAlmostEqual(
                v, u * th[0] * (1.0 - math.exp(-t / th[1])), delta=1e-14
            )
        self.assertEqual(step_response(kind, (-0.1, 0.0), th), (0.0, 0.0))

    def test_second_order_equals_runge_kutta(self) -> None:
        """The second-order response equals an independent RK4 integration."""
        kind, th, u = SECOND
        ref = rk4_second_order(th[0], th[1], th[2], u, 40, 60, 0.006 / 60)
        got = step_response(kind, T2, th, step=u)
        for a, b in zip(got, ref, strict=True):
            self.assertAlmostEqual(a, b, delta=1e-9)

    def test_jacobian_and_time_derivatives_equal_finite_differences(self) -> None:
        """Analytic derivatives equal central differences of the response."""
        for (kind, th, u), times in ((FIRST, T1), (SECOND, T2)):
            sens = step_response_sensitivities(kind, times, th, step=u)
            for j, value in enumerate(th):
                h = 1e-6 * value
                up = tuple(v + h if i == j else v for i, v in enumerate(th))
                dn = tuple(v - h if i == j else v for i, v in enumerate(th))
                fd = [
                    (a - b) / (2.0 * h)
                    for a, b in zip(
                        step_response(kind, times, up, step=u),
                        step_response(kind, times, dn, step=u),
                        strict=True,
                    )
                ]
                for row, d in zip(sens.jacobian, fd, strict=True):
                    self.assertAlmostEqual(row[j], d, delta=2e-7 * (1.0 + abs(d)))
            h = 1e-6
            plus = step_response_sensitivities(kind, [t + h for t in times], th, step=u)
            minus = step_response_sensitivities(
                kind, [t - h for t in times], th, step=u
            )
            for i in range(len(times)):
                d1 = (plus.values[i] - minus.values[i]) / (2.0 * h)
                d2 = (plus.time_derivative[i] - minus.time_derivative[i]) / (2.0 * h)
                self.assertAlmostEqual(
                    sens.time_derivative[i], d1, delta=1e-6 * (1 + abs(d1))
                )
                self.assertAlmostEqual(
                    sens.second_time_derivative[i], d2, delta=1e-6 * (1 + abs(d2))
                )

    def test_fit_recovers_exact_parameters(self) -> None:
        """A noiseless record is fitted back to 1e-10 from a 10 % wrong start."""
        for (kind, th, u), times in ((FIRST, T1), (SECOND, T2)):
            y = step_response(kind, times, th, step=u)
            start = tuple(
                1.1 * v if i != len(th) - 1 or kind == "first_order" else 0.9 * v
                for i, v in enumerate(th)
            )
            fit = fit_step_response(kind, times, y, start, step=u)
            self.assertTrue(fit.converged)
            for a, b in zip(fit.theta, th, strict=True):
                self.assertAlmostEqual(a, b, delta=1e-10 * abs(b))

    def test_refusals(self) -> None:
        """Invalid kinds, parameters and options are refused."""
        kind, th, u = SECOND
        with self.assertRaises(ValueError):
            step_response("third_order", T1, th)
        with self.assertRaises(ValueError):
            step_response(kind, T2, (1.0, 40.0, 1.0))
        with self.assertRaises(ValueError):
            step_response("first_order", T1, (1.0, -0.1))
        with self.assertRaises(ValueError):
            step_timing_effect(kind, T2, th, sd_delay=-1.0)
        with self.assertRaises(ValueError):
            step_timing_effect(kind, T2, th, order=3)
        with self.assertRaises(ValueError):
            step_timing_effect(kind, T2[:2], th)
        with self.assertRaises(ValueError):
            fit_step_response(kind, T2, T2[:3], th)


class StepTimingEffectTests(unittest.TestCase):
    """Bias and covariance of the fitted parameters under timing error."""

    def test_first_order_delay_covariance_is_the_closed_form(self) -> None:
        """For a delay ``Cov = s^2 (L f')(L f')'`` with ``L`` from a 2x2 inverse."""
        kind, (g, tau), u = FIRST
        s = 0.002
        eff = step_timing_effect(kind, T1, (g, tau), sd_delay=s, step=u)
        e = [math.exp(-t / tau) for t in T1]
        j = [(u * (1 - a), -u * g * t * a / tau**2) for t, a in zip(T1, e, strict=True)]
        fp = [u * g * a / tau for a in e]
        a11 = sum(r[0] * r[0] for r in j)
        a12 = sum(r[0] * r[1] for r in j)
        a22 = sum(r[1] * r[1] for r in j)
        det = a11 * a22 - a12 * a12
        lf = (
            (
                a22 * sum(r[0] * f for r, f in zip(j, fp, strict=True))
                - a12 * sum(r[1] * f for r, f in zip(j, fp, strict=True))
            )
            / det,
            (
                -a12 * sum(r[0] * f for r, f in zip(j, fp, strict=True))
                + a11 * sum(r[1] * f for r, f in zip(j, fp, strict=True))
            )
            / det,
        )
        for a in range(2):
            self.assertAlmostEqual(
                eff.delay_sensitivity[a], lf[a], delta=1e-10 * abs(lf[a])
            )
            for b in range(2):
                want = s * s * lf[a] * lf[b]
                self.assertAlmostEqual(
                    eff.covariance[a][b], want, delta=1e-10 * abs(want)
                )
        self.assertEqual(eff.bias, (0.0, 0.0))

    def test_delay_and_jitter_jacobian_equal_dense_finite_differences(self) -> None:
        """``dtheta/de_n`` of the exact-shift refit equals ``L[:, n] f'_n``."""
        for (kind, th, u), times in ((FIRST, T1_SMALL), (SECOND, T2_SMALL)):
            sd, sj = 0.003, 0.002
            eff = step_timing_effect(kind, times, th, sd_delay=sd, sd_jitter=sj, step=u)
            n, p = len(times), len(th)
            h = 1e-5
            zero = [0.0] * n
            jac = []
            for m in range(n):
                up = list(zero)
                dn = list(zero)
                up[m], dn[m] = h, -h
                a, b = refit(kind, times, th, u, up), refit(kind, times, th, u, dn)
                jac.append([(x - y) / (2.0 * h) for x, y in zip(a, b, strict=True)])
            f1 = step_response_sensitivities(kind, times, th, step=u).time_derivative
            for m in range(n):
                for a in range(p):
                    want = eff.estimator_matrix[a][m] * f1[m]
                    self.assertAlmostEqual(
                        jac[m][a], want, delta=1e-5 * (abs(want) + 1e-3)
                    )
            # covariance from the dense Jacobian and the timing covariance
            for a in range(p):
                for b in range(p):
                    dense = math.fsum(
                        jac[m][a] * jac[q][b] * (sd * sd + (sj * sj if m == q else 0.0))
                        for m in range(n)
                        for q in range(n)
                    )
                    self.assertAlmostEqual(
                        eff.covariance[a][b], dense, delta=1e-5 * abs(dense)
                    )
            # the delay sensitivity is the row sum of the Jacobian
            for a in range(p):
                total = math.fsum(jac[m][a] for m in range(n))
                self.assertAlmostEqual(
                    eff.delay_sensitivity[a], total, delta=1e-5 * abs(total)
                )

    def test_bias_equals_dense_second_differences_of_the_refit(self) -> None:
        """The order-two bias equals ``(1/2) sum Sigma_nm d2 theta / de_n de_m``."""
        for (kind, th, u), times in ((FIRST, T1_SMALL), (SECOND, T2_SMALL)):
            sd, sj = 0.002, 0.0015
            eff = step_timing_effect(
                kind, times, th, sd_delay=sd, sd_jitter=sj, step=u, order=2
            )
            n, p = len(times), len(th)
            h = 1e-4
            zero = [0.0] * n
            f0 = refit(kind, times, th, u, zero)
            exact = [0.0] * p
            for a in range(n):
                for b in range(a, n):
                    if a == b:
                        up = list(zero)
                        dn = list(zero)
                        up[a], dn[a] = h, -h
                        d2 = [
                            (x - 2.0 * z + y) / (h * h)
                            for x, z, y in zip(
                                refit(kind, times, th, u, up),
                                f0,
                                refit(kind, times, th, u, dn),
                                strict=True,
                            )
                        ]
                        weight = 0.5 * (sd * sd + sj * sj)
                    else:
                        pts = []
                        for sa, sb in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
                            e = list(zero)
                            e[a], e[b] = sa * h, sb * h
                            pts.append(refit(kind, times, th, u, e))
                        d2 = [
                            (p1 - p2 - p3 + p4) / (4.0 * h * h)
                            for p1, p2, p3, p4 in zip(*pts, strict=True)
                        ]
                        weight = sd * sd  # (1/2) * 2 * Sigma_ab
                    for i in range(p):
                        exact[i] += weight * d2[i]
            for got, want in zip(eff.bias, exact, strict=True):
                self.assertAlmostEqual(got, want, delta=2e-4 * abs(want))

    def test_delay_bias_against_gauss_hermite_quadrature_and_scaling(self) -> None:
        """The bias equals ``E theta_hat(d) - theta`` up to ``O(s^4)``."""
        nodes, weights = gauss_hermite(15)
        for (kind, th, u), times in ((FIRST, T1), (SECOND, T2)):
            errors = []
            for s in (0.002, 0.001):
                exact = [0.0] * len(th)
                for z, w in zip(nodes, weights, strict=True):
                    fit = refit(kind, times, th, u, [s * z] * len(times))
                    exact = [a + w * b for a, b in zip(exact, fit, strict=True)]
                eff = step_timing_effect(kind, times, th, sd_delay=s, step=u, order=2)
                errors.append(
                    [
                        abs(e - t - b)
                        for e, t, b in zip(exact, th, eff.bias, strict=True)
                    ]
                )
                for e, t, b in zip(exact, th, eff.bias, strict=True):
                    self.assertAlmostEqual(b, e - t, delta=0.05 * abs(e - t))
            for big, small in zip(errors[0], errors[1], strict=True):
                self.assertGreater(big / small, 13.0)
                self.assertLess(big / small, 18.0)

    def test_order_one_has_no_bias_and_zero_timing_has_no_effect(self) -> None:
        """Order one returns a zero bias, and no timing error means no effect."""
        kind, th, u = SECOND
        eff1 = step_timing_effect(kind, T2, th, sd_delay=0.002, step=u)
        eff2 = step_timing_effect(kind, T2, th, sd_delay=0.002, step=u, order=2)
        self.assertEqual(eff1.bias, (0.0, 0.0, 0.0))
        self.assertEqual(eff1.covariance, eff2.covariance)
        none = step_timing_effect(kind, T2, th, order=2)
        self.assertTrue(all(abs(v) < 1e-15 for v in none.bias))
        self.assertTrue(all(abs(v) < 1e-30 for row in none.covariance for v in row))
        self.assertEqual(eff1.labels, ("g", "omega_n", "zeta"))

    def test_seeded_simulation_of_delay_and_jitter(self) -> None:
        """Seeded refits have the first-order covariance and the order-two mean."""
        rng = random.Random(20261203)
        for (kind, th, u), times, count in ((FIRST, T1, 400), (SECOND, T2, 250)):
            sd, sj = 0.003, 0.003
            eff = step_timing_effect(
                kind, times, th, sd_delay=sd, sd_jitter=sj, step=u, order=2
            )
            fits = []
            for _ in range(count):
                d = rng.gauss(0.0, sd)
                shifts = [d + rng.gauss(0.0, sj) for _ in times]
                fits.append(refit(kind, times, th, u, shifts))
            for i in range(len(th)):
                m, se_m, v, se_v = moments([f[i] for f in fits])
                self.assertLess(
                    abs(v - eff.covariance[i][i]), 3.5 * se_v, msg=f"{kind} var {i}"
                )
                self.assertLess(
                    abs(m - th[i] - eff.bias[i]), 3.5 * se_m, msg=f"{kind} mean {i}"
                )


N_REC = 64
DT = 0.01
PERIOD = N_REC * DT
TIMES = tuple(n * DT for n in range(N_REC))
GAIN = 1.7
SIGMA = 0.25


def reference_signal(t: float) -> float:
    """Return the band-limited periodic reference at a time.

    Args:
        t: Time.

    Returns:
        A sum of three harmonics with 3, 7 and 12 cycles in the record.

    References:
        [EQ-MEAS-SIG-112]. No mathematical equation is evaluated.

    """
    w = 2.0 * math.pi / PERIOD
    return (
        math.sin(3 * w * t + 0.4)
        + 0.6 * math.cos(7 * w * t - 0.3)
        + 0.3 * math.sin(12 * w * t)
    )


REFERENCE = tuple(reference_signal(t) for t in TIMES)


def delayed_copy(delay: float, gain: float = GAIN) -> list[float]:
    """Return ``gain * x(t - delay)`` from the closed form.

    Args:
        delay: The delay.
        gain: The gain.

    Returns:
        The copy.

    References:
        [EQ-MEAS-SIG-112]. No mathematical equation is evaluated.

    """
    return [gain * reference_signal(t - delay) for t in TIMES]


class DelayEstimationTests(unittest.TestCase):
    """Delay estimation by the band-limited cross-correlation."""

    def test_exact_delays_are_recovered(self) -> None:
        """Noise-free copies give the delay to 1e-12 and the gain to 1e-12."""
        for delay in (0.0137, -0.2, 0.31, -0.3, 0.0, 0.0049, 0.4):
            est = estimate_delay(REFERENCE, delayed_copy(delay), DT)
            wrapped = delay - PERIOD * math.floor(delay / PERIOD + 0.5)
            self.assertAlmostEqual(est.delay, wrapped, delta=1e-12)
            self.assertAlmostEqual(est.gain, GAIN, delta=1e-12)
            self.assertLess(est.residual_sd, 1e-12)

    def test_exact_shift_route_agrees(self) -> None:
        """A copy made with the exact Fourier shift gives the same delay."""
        shifted = [GAIN * v for v in periodic_shift(REFERENCE, -0.0137 / DT)]
        est = estimate_delay(REFERENCE, shifted, DT)
        self.assertAlmostEqual(est.delay, 0.0137, delta=1e-12)

    def test_correlation_at_integer_lags_is_the_circular_sum(self) -> None:
        """``C(l dt)`` equals the brute-force circular cross-correlation."""
        copy = delayed_copy(0.0137)
        n = N_REC
        for lag in (0, 1, 5, 17, 40, 63):
            brute = sum(copy[i] * REFERENCE[(i - lag) % n] for i in range(n))
            got = band_limited_correlation(REFERENCE, copy, DT, lag * DT)
            self.assertAlmostEqual(got, brute, delta=1e-12 * abs(brute) + 1e-12)

    def test_correlation_derivatives_equal_finite_differences(self) -> None:
        """``C'`` and ``C''`` equal central differences of ``C`` and ``C'``."""
        copy = delayed_copy(0.0137)
        d, h = 0.0211, 1e-6
        c1 = band_limited_correlation(REFERENCE, copy, DT, d, derivative=1)
        fd1 = (
            band_limited_correlation(REFERENCE, copy, DT, d + h)
            - band_limited_correlation(REFERENCE, copy, DT, d - h)
        ) / (2.0 * h)
        self.assertAlmostEqual(c1, fd1, delta=1e-6 * abs(c1))
        c2 = band_limited_correlation(REFERENCE, copy, DT, d, derivative=2)
        fd2 = (
            band_limited_correlation(REFERENCE, copy, DT, d + h, derivative=1)
            - band_limited_correlation(REFERENCE, copy, DT, d - h, derivative=1)
        ) / (2.0 * h)
        self.assertAlmostEqual(c2, fd2, delta=1e-6 * abs(c2))

    def test_energies_and_diagonal_information(self) -> None:
        """``sum x'^2`` equals the spectral derivative energy and ``sum x x' = 0``."""
        est = estimate_delay(REFERENCE, delayed_copy(0.0137), DT, noise_sd=SIGMA)
        deriv = spectral_derivative(REFERENCE, DT)
        self.assertAlmostEqual(
            est.derivative_energy,
            math.fsum(v * v for v in deriv),
            delta=1e-10 * est.derivative_energy,
        )
        self.assertAlmostEqual(
            est.reference_energy,
            math.fsum(v * v for v in REFERENCE),
            delta=1e-12 * est.reference_energy,
        )
        cross = math.fsum(a * b for a, b in zip(REFERENCE, deriv, strict=True))
        self.assertLess(abs(cross), 1e-10 * est.reference_energy)
        # the shifted reference keeps its energy (orthogonal shift)
        for shift in (0.3, -2.7, 11.1):
            moved = periodic_shift(REFERENCE, shift)
            self.assertAlmostEqual(
                math.fsum(v * v for v in moved),
                est.reference_energy,
                delta=1e-10 * est.reference_energy,
            )
        # without noise the curvature equals -a sum x'^2, so the two forms agree
        self.assertAlmostEqual(
            est.curvature,
            -GAIN * est.derivative_energy,
            delta=1e-9 * abs(est.curvature),
        )
        self.assertAlmostEqual(
            est.curvature_sd, est.information_sd, delta=1e-9 * est.information_sd
        )
        want = SIGMA / (GAIN * math.sqrt(est.derivative_energy))
        self.assertAlmostEqual(est.information_sd, want, delta=1e-9 * want)

    def test_refusals(self) -> None:
        """Invalid records, a Nyquist component and a zero copy are refused."""
        with self.assertRaises(ValueError):
            estimate_delay(REFERENCE, REFERENCE[:-1], DT)
        with self.assertRaises(ValueError):
            estimate_delay(REFERENCE, REFERENCE, 0.0)
        with self.assertRaises(ValueError):
            estimate_delay(REFERENCE, [0.0] * N_REC, DT)
        with self.assertRaises(ValueError):
            estimate_delay([0.0] * N_REC, REFERENCE, DT)
        nyquist = [v + 0.5 * (-1) ** i for i, v in enumerate(REFERENCE)]
        with self.assertRaises(ValueError):
            estimate_delay(nyquist, REFERENCE, DT)
        with self.assertRaises(ValueError):
            estimate_delay(REFERENCE, REFERENCE, DT, oversample=1)
        with self.assertRaises(ValueError):
            band_limited_correlation(REFERENCE, REFERENCE, DT, 0.0, derivative=3)

    def test_seeded_noise_delay_variance_and_coverage(self) -> None:
        """Seeded noisy copies match the Fisher variance and the coverage."""
        rng = random.Random(7)
        delay = 0.0137
        count = 260
        errors, covered, curv_covered, gains, joint = [], 0, 0, [], []
        base = delayed_copy(delay)
        info = None
        for _ in range(count):
            noise = [rng.gauss(0.0, SIGMA) for _ in TIMES]
            copy = [a + b for a, b in zip(base, noise, strict=True)]
            est = estimate_delay(REFERENCE, copy, DT)
            info = est
            errors.append(est.delay - delay)
            covered += abs(est.delay - delay) <= 1.96 * est.information_sd
            curv_covered += abs(est.delay - delay) <= 1.96 * est.curvature_sd
            gains.append(est.gain)
            joint.append(est.gain - fitted_gain(REFERENCE, copy, DT, delay))
        assert info is not None
        eff = delay_gain_effect(REFERENCE, DT, GAIN, SIGMA)
        m, se_m, v, se_v = moments(errors)
        self.assertLess(abs(m), 3.5 * se_m)
        self.assertLess(abs(v - eff.delay_sd**2), 3.5 * se_v)
        mcse = math.sqrt(0.95 * 0.05 / count)
        self.assertLess(abs(covered / count - 0.95), 3.5 * mcse)
        self.assertLess(abs(curv_covered / count - 0.95), 3.5 * mcse)
        mg, se_g, vg, se_vg = moments(gains)
        self.assertLess(abs(vg - eff.gain_sd**2), 3.5 * se_vg)
        # paired difference: the gain at the estimated delay minus the gain at the
        # true delay has the mean sigma^2 / (2 a sum x^2) of the joint bias
        mj, se_j, _, _ = moments(joint)
        self.assertLess(abs(mj - eff.joint_bias), 3.5 * se_j)
        self.assertGreater(mj, 3.0 * se_j)

    def test_gain_loss_from_a_wrong_delay_is_exact(self) -> None:
        """A gain fitted at a delay error ``e`` equals the exact Fourier-shift sum."""
        eff0 = delay_gain_effect(REFERENCE, DT, GAIN, SIGMA)
        self.assertEqual(eff0.loss_factor, 1.0)
        self.assertEqual(eff0.loss_bias, 0.0)
        base = delayed_copy(0.0137)
        energy = math.fsum(v * v for v in REFERENCE)
        for err in (0.001, -0.004, 0.02):
            brute = (
                GAIN
                * math.fsum(
                    a * b
                    for a, b in zip(
                        periodic_shift(REFERENCE, -(0.0137 + err) / DT),
                        periodic_shift(REFERENCE, -0.0137 / DT),
                        strict=True,
                    )
                )
                / energy
            )
            got = fitted_gain(REFERENCE, base, DT, 0.0137 + err)
            self.assertAlmostEqual(got, brute, delta=1e-12)

    def test_loss_factor_equals_gauss_hermite_and_first_order_scaling(self) -> None:
        """The mean gain over a Gaussian delay error equals the loss factor."""
        nodes, weights = gauss_hermite(25)
        base = delayed_copy(0.0137, 1.0)
        residuals = []
        for s in (0.004, 0.002):
            mean = math.fsum(
                w * fitted_gain(REFERENCE, base, DT, 0.0137 + s * z)
                for z, w in zip(nodes, weights, strict=True)
            )
            eff = delay_gain_effect(REFERENCE, DT, 1.0, SIGMA, delay_sd_external=s)
            self.assertAlmostEqual(eff.loss_factor, mean, delta=1e-10)
            self.assertAlmostEqual(eff.loss_bias, mean - 1.0, delta=1e-10)
            residuals.append(abs(eff.loss_bias - eff.loss_bias_first_order))
            self.assertLess(eff.loss_bias, 0.0)
        self.assertGreater(residuals[0] / residuals[1], 14.0)
        self.assertLess(residuals[0] / residuals[1], 18.0)


if __name__ == "__main__":
    unittest.main()
