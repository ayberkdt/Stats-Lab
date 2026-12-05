"""Tests for the effect of a timing error on a sine fit and a first-order calibration.

No roadmap fixture prints values for this method, so no ``FX-`` identifier is
used. Every expected number is a formula recomputed here by a different route
(closed forms of the whole-period sine fit, exact shifting of the test
signals, quadrature over the delay density) or a seeded simulation that is
only compared within a few Monte Carlo standard errors.

References:
    [EQ-MEAS-SIG-082], [EQ-MEAS-SIG-093], [EQ-MEAS-SIG-094].

"""

from __future__ import annotations

import math
import random
import unittest

from uncertis.measurement import (
    Sinusoid,
    dynamic_calibration_timing_effect,
    first_order_parameters,
    first_order_response,
    fit_first_order_calibration,
    jitter_amplitude_factor,
    sine_fit,
    sine_fit_gain,
    sine_fit_timing_effect,
)

N = 40
DT = 0.01
TIMES = tuple(n * DT for n in range(N))
PERIOD = N * DT
W1 = 2.0 * math.pi * 2.0 / PERIOD
W2 = 2.0 * math.pi * 4.0 / PERIOD
GAIN = 2.0
TAU = 0.01
AMPS = (1.0, 0.5)
PHASES = (0.3, -0.4)


def signal(times: tuple[float, ...], shifts: tuple[float, ...] | float) -> list[float]:
    """Return the input test signal evaluated at ``t + shift``.

    Args:
        times: Nominal times.
        shifts: One shift for all samples or one per sample.

    Returns:
        ``sum_k A_k sin(omega_k (t + e) + phi_k)``.

    References:
        [EQ-MEAS-SIG-093]. No mathematical equation is evaluated.

    """
    sh = [shifts] * len(times) if isinstance(shifts, float) else list(shifts)
    return [
        sum(
            a * math.sin(w * (t + e) + p)
            for a, w, p in zip(AMPS, (W1, W2), PHASES, strict=True)
        )
        for t, e in zip(times, sh, strict=True)
    ]


def response(
    times: tuple[float, ...], shifts: tuple[float, ...] | float
) -> list[float]:
    """Return the steady-state output of the first-order system at ``t + shift``.

    Args:
        times: Nominal times.
        shifts: One shift for all samples or one per sample.

    Returns:
        The output of ``g / (1 + j omega tau)`` for the input of :func:`signal`.

    References:
        [EQ-MEAS-SIG-094]. No mathematical equation is evaluated.

    """
    sh = [shifts] * len(times) if isinstance(shifts, float) else list(shifts)
    parts = [
        (a, w, p, *first_order_response(w, GAIN, TAU))
        for a, w, p in zip(AMPS, (W1, W2), PHASES, strict=True)
    ]
    return [
        sum(a * g * math.sin(w * (t + e) + p + ph) for a, w, p, g, ph in parts)
        for t, e in zip(times, sh, strict=True)
    ]


def moments(values: list[float]) -> tuple[float, float, float]:
    """Return the mean, variance and standard error of the variance.

    Args:
        values: A sample.

    Returns:
        ``(mean, variance, se_variance)`` with the standard error from the
        fourth central moment.

    References:
        [REF-UNCERTIS-VALIDATION]. No mathematical equation is evaluated.

    """
    n = len(values)
    m = math.fsum(values) / n
    v = math.fsum((a - m) ** 2 for a in values) / (n - 1)
    m4 = math.fsum((a - m) ** 4 for a in values) / n
    return m, v, math.sqrt(max(m4 - v * v, 0.0) / n)


class SineFitTests(unittest.TestCase):
    """The least-squares fit and its gain matrix."""

    def test_fit_recovers_signal_and_offset(self) -> None:
        """A noiseless sum of sines with an offset is recovered at rounding."""
        y = [v + 0.4 for v in signal(TIMES, 0.0)]
        fit = sine_fit(TIMES, y, (W1, W2))
        self.assertAlmostEqual(fit.offset, 0.4, delta=1e-12)
        for got, want in zip(fit.amplitudes, AMPS, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)
        for got, want in zip(fit.phases, PHASES, strict=True):
            self.assertAlmostEqual(got, want, delta=1e-12)

    def test_whole_period_gain_matrix_is_the_closed_form(self) -> None:
        """For whole periods ``L`` has rows ``1/N``, ``2 sin / N``, ``2 cos / N``."""
        gain = sine_fit_gain(TIMES, (W1, W2))
        self.assertEqual(len(gain), 5)
        for n, t in enumerate(TIMES):
            column = (
                1.0 / N,
                2.0 / N * math.sin(W1 * t),
                2.0 / N * math.cos(W1 * t),
                2.0 / N * math.sin(W2 * t),
                2.0 / N * math.cos(W2 * t),
            )
            for row, want in zip(gain, column, strict=True):
                self.assertAlmostEqual(row[n], want, delta=1e-13)

    def test_refusals(self) -> None:
        """Invalid frequencies, lengths and designs are refused."""
        y = signal(TIMES, 0.0)
        with self.assertRaises(ValueError):
            sine_fit(TIMES, y, (W1, W1))
        with self.assertRaises(ValueError):
            sine_fit(TIMES, y, (-W1,))
        with self.assertRaises(ValueError):
            sine_fit(TIMES, y[:-1], (W1,))
        with self.assertRaises(ValueError):
            sine_fit(TIMES[:3], y[:3], (W1, W2))
        with self.assertRaises(ValueError):
            sine_fit_timing_effect(TIMES, (), 1e-3)
        with self.assertRaises(ValueError):
            sine_fit_timing_effect(TIMES, (Sinusoid(0.0, W1, 0.0),), 1e-3)
        with self.assertRaises(ValueError):
            sine_fit_timing_effect(TIMES, (Sinusoid(1.0, W1, 0.0),), 1e-3, order=3)


class DelayTests(unittest.TestCase):
    """A delay common to all samples."""

    def test_exact_shift_moves_the_phase_by_omega_d(self) -> None:
        """A shifted record has the amplitude unchanged and phase ``+ omega d``."""
        for d in (1e-3, -0.004, 0.02, 0.3):
            fit = sine_fit(TIMES, signal(TIMES, d), (W1, W2))
            for got, a in zip(fit.amplitudes, AMPS, strict=True):
                self.assertAlmostEqual(got, a, delta=1e-12)
            for got, p, w in zip(fit.phases, PHASES, (W1, W2), strict=True):
                diff = got - (p + w * d)
                wrapped = math.atan2(math.sin(diff), math.cos(diff))
                self.assertAlmostEqual(wrapped, 0.0, delta=1e-12)

    def test_first_order_covariance_of_a_delay(self) -> None:
        """Order one: phase covariance ``s^2 omega_i omega_j``, no amplitude part."""
        s = 2e-3
        comps = [
            Sinusoid(a, w, p) for a, w, p in zip(AMPS, (W1, W2), PHASES, strict=True)
        ]
        eff = sine_fit_timing_effect(TIMES, comps, s, correlation="common")
        ws = (W1, W2)
        cov = eff.covariance_polar
        for i in range(2):
            for j in range(2):
                self.assertAlmostEqual(
                    cov[2 + i][2 + j], s * s * ws[i] * ws[j], delta=1e-14
                )
                self.assertAlmostEqual(cov[i][j], 0.0, delta=1e-14)
                self.assertAlmostEqual(cov[i][2 + j], 0.0, delta=1e-14)
        self.assertEqual(eff.bias_polar, (0.0,) * 4)
        self.assertEqual(eff.bias_theta, (0.0,) * 5)

    def test_order_two_delay_has_no_amplitude_or_phase_bias(self) -> None:
        """With the curvature term the order-two bias of a delay vanishes."""
        s = 3e-3
        comps = [
            Sinusoid(a, w, p) for a, w, p in zip(AMPS, (W1, W2), PHASES, strict=True)
        ]
        eff = sine_fit_timing_effect(TIMES, comps, s, correlation="common", order=2)
        for b in eff.bias_polar:
            self.assertAlmostEqual(b, 0.0, delta=1e-15)
        # the coefficients themselves carry the bias -omega^2 s^2 theta / 2
        for k, w in enumerate((W1, W2)):
            for idx in (1 + 2 * k, 2 + 2 * k):
                want = -0.5 * w * w * s * s * eff.theta[idx]
                self.assertAlmostEqual(
                    eff.bias_theta[idx], want, delta=1e-13 * abs(want)
                )

    def test_order_two_bias_error_falls_by_sixteen_per_halving(self) -> None:
        """The coefficient bias differs from the exact one by ``O(s^4)``."""
        comps = [Sinusoid(1.0, W1, 0.3)]
        errors = []
        for s in (4e-3, 2e-3):
            eff = sine_fit_timing_effect(
                TIMES, comps, s, correlation="independent", order=2
            )
            exact = (jitter_amplitude_factor(W1, s) - 1.0) * eff.theta[1]
            errors.append(abs(eff.bias_theta[1] - exact))
        self.assertAlmostEqual(errors[0] / errors[1], 16.0, delta=0.5)
        # the leading error is omega^4 s^4 theta / 8
        want = (W1 * 4e-3) ** 4 / 8.0 * abs(eff.theta[1])
        self.assertAlmostEqual(errors[0], want, delta=0.01 * want)


class JitterTests(unittest.TestCase):
    """Independent timing errors per sample."""

    def test_first_order_covariance_against_direct_sums(self) -> None:
        """``Cov(theta) = s^2 sum_n x'_n^2 l_n l_n'`` with the closed-form ``L``."""
        s, amp, ph = 1.5e-3, 1.3, 0.7
        eff = sine_fit_timing_effect(
            TIMES, (Sinusoid(amp, W1, ph),), s, correlation="independent"
        )
        lp = [2.0 / N * math.sin(W1 * t) for t in TIMES]
        lq = [2.0 / N * math.cos(W1 * t) for t in TIMES]
        d1 = [amp * W1 * math.cos(W1 * t + ph) for t in TIMES]
        vpp = s * s * math.fsum(d * d * a * a for d, a in zip(d1, lp, strict=True))
        vqq = s * s * math.fsum(d * d * a * a for d, a in zip(d1, lq, strict=True))
        vpq = (
            s * s * math.fsum(d * d * a * b for d, a, b in zip(d1, lp, lq, strict=True))
        )
        cov = eff.covariance_theta
        for got, want in ((cov[1][1], vpp), (cov[2][2], vqq), (cov[1][2], vpq)):
            self.assertAlmostEqual(got, want, delta=1e-12 * vpp)
        p, q = amp * math.cos(ph), amp * math.sin(ph)
        r = math.hypot(p, q)
        var_r = (p * p * vpp + 2 * p * q * vpq + q * q * vqq) / (r * r)
        var_phi = (q * q * vpp - 2 * p * q * vpq + p * p * vqq) / r**4
        self.assertAlmostEqual(eff.covariance_polar[0][0], var_r, delta=1e-12 * var_r)
        self.assertAlmostEqual(
            eff.covariance_polar[1][1], var_phi, delta=1e-12 * var_phi
        )

    def test_simulated_jitter_amplitude_and_phase(self) -> None:
        """Seeded jitter: mean and variance of the fitted amplitude and phase."""
        s, amp, ph, draws = 4e-3, 1.0, 0.3, 3000
        comps = (Sinusoid(amp, W2, ph),)
        o2 = sine_fit_timing_effect(TIMES, comps, s, correlation="independent", order=2)
        o1 = sine_fit_timing_effect(TIMES, comps, s, correlation="independent")
        gain = sine_fit_gain(TIMES, (W2,))
        rng = random.Random(20261203)
        amps, phs = [], []
        for _ in range(draws):
            y = [math.sin(W2 * (t + rng.gauss(0.0, s)) + ph) for t in TIMES]
            th = [math.fsum(a * b for a, b in zip(row, y, strict=True)) for row in gain]
            amps.append(math.hypot(th[1], th[2]))
            phs.append(math.atan2(th[2], th[1]))
        for k, vals in enumerate((amps, phs)):
            mean, var, se_var = moments(vals)
            truth = (amp, ph)[k]
            se_mean = math.sqrt(var / draws)
            self.assertLess(abs(mean - (truth + o2.bias_polar[k])) / se_mean, 4.0)
            self.assertLess(abs(var - o1.covariance_polar[k][k]) / se_var, 4.0)
        # the amplitude bias is real: the unbiased value is rejected
        mean_amp, var_amp, _ = moments(amps)
        self.assertGreater(abs(mean_amp - amp) / math.sqrt(var_amp / draws), 10.0)


class FirstOrderSystemTests(unittest.TestCase):
    """Gain, phase and the parameters of ``g / (1 + j omega tau)``."""

    def test_parameters_invert_the_response(self) -> None:
        """``first_order_parameters`` inverts ``first_order_response`` and the fit."""
        for w in (W1, W2):
            g_ratio, phase = first_order_response(w, GAIN, TAU)
            g, tau = first_order_parameters(w, g_ratio, phase)
            self.assertAlmostEqual(g, GAIN, delta=1e-14)
            self.assertAlmostEqual(tau, TAU, delta=1e-16)
        gains, phases, gg, tt = fit_first_order_calibration(
            TIMES, signal(TIMES, 0.0), response(TIMES, 0.0), (W1, W2)
        )
        for k, w in enumerate((W1, W2)):
            want_g, want_p = first_order_response(w, GAIN, TAU)
            self.assertAlmostEqual(gains[k], want_g, delta=1e-12)
            self.assertAlmostEqual(phases[k], want_p, delta=1e-12)
            self.assertAlmostEqual(gg[k], GAIN, delta=1e-12)
            self.assertAlmostEqual(tt[k], TAU, delta=1e-14)

    def _delay_effect(self, s_out: float, s_in: float) -> tuple[float, ...]:
        """Return the standard deviations and check the closed-form covariance.

        Args:
            s_out: Standard deviation of the output delay.
            s_in: Standard deviation of the input delay.

        Returns:
            The covariance-defining standard deviation ``sqrt(s_out^2 +
            s_in^2)``, as a one-element tuple.

        References:
            [EQ-MEAS-SIG-094]. No mathematical equation is evaluated.

        """
        eff = dynamic_calibration_timing_effect(
            TIMES,
            (W1, W2),
            GAIN,
            TAU,
            input_amplitudes=AMPS,
            input_phases=PHASES,
            sd_output=s_out,
            sd_input=s_in,
        )
        s2 = s_out**2 + s_in**2
        ws = (W1, W2)
        cov = eff.covariance
        for i in range(2):
            ti = 1.0 + (ws[i] * TAU) ** 2
            for j in range(2):
                tj = 1.0 + (ws[j] * TAU) ** 2
                self.assertAlmostEqual(cov[i][j], 0.0, delta=1e-15)  # G
                self.assertAlmostEqual(
                    cov[2 + i][2 + j], ws[i] * ws[j] * s2, delta=1e-14
                )
                self.assertAlmostEqual(cov[6 + i][6 + j], ti * tj * s2, delta=1e-14)
                want_g = GAIN**2 * TAU**2 * ws[i] ** 2 * ws[j] ** 2 * s2
                self.assertAlmostEqual(cov[4 + i][4 + j], want_g, delta=1e-12 * want_g)
            # cov(g, tau) at the same frequency
            want_gt = GAIN * TAU * ws[i] ** 2 * ti * s2
            self.assertAlmostEqual(cov[4 + i][6 + i], want_gt, delta=1e-12 * want_gt)
        self.assertEqual(eff.bias, (0.0,) * 8)
        return (math.sqrt(s2),)

    def test_output_delay_closed_forms(self) -> None:
        """An output delay: ``Var Phi = omega^2 s^2``, ``Var tau`` closed form."""
        self._delay_effect(2e-3, 0.0)

    def test_input_and_output_delays_add(self) -> None:
        """Independent delays of the two records add their variances."""
        self._delay_effect(2e-3, 1.5e-3)
        self._delay_effect(0.0, 1.5e-3)

    def test_exact_shift_error_of_the_first_order_map_is_second_order(self) -> None:
        """Shifting the output exactly: ``Phi`` exact, ``tau`` error falls by four."""
        errors = []
        for d in (1e-3, 5e-4):
            _, phases, _, tt = fit_first_order_calibration(
                TIMES, signal(TIMES, 0.0), response(TIMES, d), (W1, W2)
            )
            for k, w in enumerate((W1, W2)):
                want = first_order_response(w, GAIN, TAU)[1] + w * d
                self.assertAlmostEqual(phases[k], want, delta=1e-12)
            first_order = -(1.0 + (W2 * TAU) ** 2) * d
            errors.append(abs((tt[1] - TAU) - first_order))
        self.assertAlmostEqual(errors[0] / errors[1], 4.0, delta=0.3)

    def test_delay_bias_against_quadrature(self) -> None:
        """The order-two bias of ``tau`` and ``g`` matches the quadrature bias."""
        rel: dict[tuple[str, int], list[float]] = {}
        for s in (1e-3, 5e-4):
            eff = dynamic_calibration_timing_effect(
                TIMES,
                (W1, W2),
                GAIN,
                TAU,
                input_amplitudes=AMPS,
                input_phases=PHASES,
                sd_output=s,
                order=2,
            )
            nodes = 4001
            half = 8.0 * s
            h = 2.0 * half / (nodes - 1)
            for k, w in enumerate((W1, W2)):
                g0, p0 = first_order_response(w, GAIN, TAU)
                tot = [0.0, 0.0, 0.0]
                for i in range(nodes):
                    d = -half + i * h
                    dens = math.exp(-0.5 * (d / s) ** 2) / (
                        s * math.sqrt(2.0 * math.pi)
                    )
                    g, tau = first_order_parameters(w, g0, p0 + w * d)
                    tot[0] += dens * h
                    tot[1] += dens * h * (g - GAIN)
                    tot[2] += dens * h * (tau - TAU)
                exact = {"g": tot[1] / tot[0], "tau": tot[2] / tot[0]}
                got = {"g": eff.bias[4 + k], "tau": eff.bias[6 + k]}
                for name in ("g", "tau"):
                    rel.setdefault((name, k), []).append(
                        abs(got[name] - exact[name]) / abs(exact[name])
                    )
                self.assertAlmostEqual(eff.bias[k], 0.0, delta=1e-15)
        for key, (big, small) in rel.items():
            self.assertLess(big, 0.03, msg=str(key))
            self.assertAlmostEqual(big / small, 4.0, delta=0.6, msg=str(key))

    def _simulate(self, seed: int, out_common: bool) -> None:
        """Compare a seeded simulation with the first- and second-order moments.

        Args:
            seed: Seed of the generator.
            out_common: ``True`` for an output delay with independent input
                jitter, ``False`` for output jitter with an input delay.

        References:
            [EQ-MEAS-SIG-094]. No mathematical equation is evaluated.

        """
        s_out, s_in, draws = (1e-3, 5e-4, 2500)
        kw = dict(
            input_amplitudes=AMPS,
            input_phases=PHASES,
            sd_output=s_out,
            sd_input=s_in,
            correlation_output="common" if out_common else "independent",
            correlation_input="independent" if out_common else "common",
        )
        o1 = dynamic_calibration_timing_effect(
            TIMES, (W1, W2), GAIN, TAU, order=1, **kw
        )
        o2 = dynamic_calibration_timing_effect(
            TIMES, (W1, W2), GAIN, TAU, order=2, **kw
        )
        rng = random.Random(seed)
        rows = []
        for _ in range(draws):
            e_out = (
                [rng.gauss(0.0, s_out)] * N
                if out_common
                else [rng.gauss(0.0, s_out) for _ in range(N)]
            )
            e_in = (
                [rng.gauss(0.0, s_in) for _ in range(N)]
                if out_common
                else [rng.gauss(0.0, s_in)] * N
            )
            g_ratio, phase, g, tau = fit_first_order_calibration(
                TIMES,
                signal(TIMES, tuple(e_in)),
                response(TIMES, tuple(e_out)),
                (W1, W2),
            )
            rows.append(g_ratio + phase + g + tau)
        for i, label in enumerate(o1.labels):
            mean, var, se_var = moments([r[i] for r in rows])
            predicted = o1.values[i] + o2.bias[i]
            self.assertLess(
                abs(mean - predicted) / math.sqrt(var / draws), 4.0, msg=f"mean {label}"
            )
            self.assertLess(
                abs(var - o1.covariance[i][i]) / se_var, 4.0, msg=f"variance {label}"
            )
        # the first-order covariance between phases of the two frequencies
        a = [r[2] for r in rows]
        b = [r[3] for r in rows]
        ma, mb = math.fsum(a) / draws, math.fsum(b) / draws
        prods = [(x - ma) * (y - mb) for x, y in zip(a, b, strict=True)]
        mp, vp, _ = moments(prods)
        self.assertLess(abs(mp - o1.covariance[2][3]) / math.sqrt(vp / draws), 4.0)

    def test_simulation_output_delay_with_input_jitter(self) -> None:
        """Seeded records, output delay and input jitter, within 4 standard errors."""
        self._simulate(12, True)

    def test_simulation_output_jitter_with_input_delay(self) -> None:
        """Seeded records, output jitter and input delay, within 4 standard errors."""
        self._simulate(13, False)

    def test_refusals(self) -> None:
        """Invalid system parameters and options are refused."""
        with self.assertRaises(ValueError):
            dynamic_calibration_timing_effect(TIMES, (W1,), GAIN, 0.0)
        with self.assertRaises(ValueError):
            dynamic_calibration_timing_effect(
                TIMES, (W1,), GAIN, TAU, input_amplitudes=(1.0, 2.0)
            )
        with self.assertRaises(ValueError):
            dynamic_calibration_timing_effect(
                TIMES, (W1,), GAIN, TAU, sd_output=1e-3, correlation_output="burst"
            )
        with self.assertRaises(ValueError):
            dynamic_calibration_timing_effect(TIMES, (W1,), GAIN, TAU, sd_output=-1.0)
        with self.assertRaises(ValueError):
            first_order_parameters(W1, 1.0, 1.6)
        with self.assertRaises(ValueError):
            first_order_response(-1.0, GAIN, TAU)


if __name__ == "__main__":
    unittest.main()
