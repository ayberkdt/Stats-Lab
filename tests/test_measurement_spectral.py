"""Tests for Lomb-Scargle, coherence, STFT, multitaper, Allan intervals and sensors.

Where a fixture of the measurement roadmap applies its ID is in the test name
(FX-10-DFT: ``1 + 3 cos(2 pi 5 n / 64)`` has ``X_5 = 96``; FX-10-SP1065-SUITES:
the 1000-point generator set and its printed overlapping deviation at
``m = 10``). The other tests compare against closed forms recomputed here
(no fixture): the classical periodogram on even sampling, the chi-square
quantiles of two and four degrees of freedom, the second-order step and
frequency response. Monte Carlo runs use fixed seeds and are independent
checks within a few standard errors, never expected values.

References:
    [EQ-MEAS-SIG-009], [EQ-MEAS-SIG-010], [EQ-MEAS-SIG-011],
    [EQ-MEAS-SIG-012], [EQ-MEAS-SIG-013], [EQ-MEAS-SIG-014],
    [EQ-MEAS-SIG-015], [EQ-MEAS-SIG-016], [EQ-MEAS-SIG-017],
    [REF-RILEY-2008], [REF-WELCH-1967].

"""

from __future__ import annotations

import cmath
import math
import random
import statistics
import unittest

from uncertis.measurement import (
    SecondOrderSensor,
    allan_confidence_interval,
    allan_deviation_interval,
    allan_edf,
    cross_spectrum,
    dft,
    hann_window,
    identify_noise_lag1,
    lomb_scargle,
    multitaper_psd,
    sine_tapers,
    stability_estimate,
    stft,
    welch_psd,
)

# FX-10-DFT: x_n = 1 + 3 cos(2 pi 5 n / 64); X_0 = 64, X_5 = 96.
FX_DFT_X = [1.0 + 3.0 * math.cos(2.0 * math.pi * 5 * n / 64) for n in range(64)]


def _suite_1000() -> list[float]:
    """Return the SP 1065 1000-point set (FX-10-SP1065-SUITES).

    Returns:
        ``n_(i+1) = 16807 n_i mod 2147483647`` from the seed 1234567890,
        divided by 2147483647, starting with the seed itself.

    References:
        [REF-RILEY-2008]. No mathematical equation is evaluated.

    """
    n = 1234567890
    out = []
    for _ in range(1000):
        out.append(n / 2147483647)
        n = 16807 * n % 2147483647
    return out


def _chi2_quantile_bisect(p: float, dof: int) -> float:
    """Return the chi-square quantile for 2 or 4 degrees of freedom by bisection.

    Args:
        p: Cumulative probability.
        dof: 2 or 4, where the cdf is elementary.

    Returns:
        The quantile, to 1e-14 relative.

    References:
        [EQ-MEAS-SIG-013]. The cdf is ``1 - e^(-x/2)`` (2) and
        ``1 - e^(-x/2)(1 + x/2)`` (4).

    """

    def cdf(x: float) -> float:
        """Return the elementary chi-square cdf.

        Args:
            x: Evaluation point.

        Returns:
            The cdf for ``dof`` of 2 or 4.

        References:
            [EQ-MEAS-SIG-013]. Closed forms stated in the enclosing function.

        """
        if dof == 2:
            return 1.0 - math.exp(-x / 2.0)
        return 1.0 - math.exp(-x / 2.0) * (1.0 + x / 2.0)

    lo, hi = 0.0, 200.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


class LombScargleTests(unittest.TestCase):
    """Lomb-Scargle periodogram."""

    def test_even_sampling_equals_classical_periodogram(self) -> None:
        """On even sampling both models equal ``|X_k|^2 / N`` (closed form)."""
        rng = random.Random(11)
        n, dt = 50, 0.1
        y = [rng.gauss(2.0, 1.0) for _ in range(n)]
        t = [i * dt for i in range(n)]
        spec = dft(y)
        freqs = [k / (n * dt) for k in range(1, 25)]
        for floating in (True, False):
            ls = lomb_scargle(t, y, freqs, floating_mean=floating)
            for k, p in enumerate(ls.power, start=1):
                self.assertAlmostEqual(p / (abs(spec[k]) ** 2 / n), 1.0, delta=1e-11)

    def test_fx_10_dft_bin_power(self) -> None:
        """FX-10-DFT: ``X_5 = 96`` gives power ``96^2 / 64 = 144``, fraction 1."""
        t = [float(i) for i in range(64)]
        for floating in (True, False):
            ls = lomb_scargle(t, FX_DFT_X, [5.0 / 64.0], floating_mean=floating)
            self.assertAlmostEqual(ls.power[0], 96.0**2 / 64.0, delta=1e-9)
            # the sinusoid is the whole variation about the mean
            self.assertAlmostEqual(ls.fraction[0], 1.0, delta=1e-12)
        self.assertAlmostEqual(ls.sum_squares, 9.0 * 64.0 / 2.0, delta=1e-9)

    def test_uneven_sampling_recovers_sinusoid_and_offset(self) -> None:
        """A noiseless offset sinusoid on uneven times is fitted exactly."""
        rng = random.Random(5)
        t = sorted(rng.uniform(0.0, 20.0) for _ in range(80))
        f0 = 0.37
        y = [3.0 + 2.0 * math.cos(2.0 * math.pi * f0 * v + 0.6) for v in t]
        grid = [0.01 * k for k in range(1, 120)]
        grid.append(f0)
        ls = lomb_scargle(t, y, grid)
        self.assertAlmostEqual(ls.fraction[-1], 1.0, delta=1e-12)
        best = max(range(len(grid)), key=lambda i: ls.power[i])
        self.assertEqual(grid[best], f0)
        # order of the samples does not matter
        paired = list(zip(t, y, strict=True))
        rng.shuffle(paired)
        shuffled = lomb_scargle([p[0] for p in paired], [p[1] for p in paired], [f0])
        self.assertAlmostEqual(shuffled.power[0], ls.power[-1], delta=1e-9)
        classical = lomb_scargle(t, y, [f0], floating_mean=False)
        self.assertLessEqual(classical.fraction[0], 1.0 + 1e-12)
        self.assertGreater(classical.fraction[0], 0.9)

    def test_degenerate_and_invalid_inputs(self) -> None:
        """The Nyquist bin of even sampling is nan; bad inputs are refused."""
        t = [float(i) for i in range(8)]
        y = [1.0, -1.0, 2.0, 0.5, -0.3, 0.8, 0.1, -2.0]
        ls = lomb_scargle(t, y, [0.5])
        self.assertTrue(math.isnan(ls.power[0]))
        with self.assertRaises(ValueError):
            lomb_scargle(t, [1.0] * 8, [0.1])
        with self.assertRaises(ValueError):
            lomb_scargle(t, y, [0.0])
        with self.assertRaises(ValueError):
            lomb_scargle([1.0] * 8, y, [0.1])
        with self.assertRaises(ValueError):
            lomb_scargle(t[:2], y[:2], [0.1])


class CrossSpectrumTests(unittest.TestCase):
    """Cross-PSD and coherence."""

    def test_identical_signals_have_unit_coherence_and_welch_psd(self) -> None:
        """Coherence of ``x`` with itself is 1 and its cross-PSD is the Welch PSD."""
        rng = random.Random(3)
        x = [rng.gauss(0.0, 0.3) for _ in range(512)]
        cs = cross_spectrum(x, x, 100.0, segment_length=64, window=hann_window(64))
        ref = welch_psd(x, 100.0, segment_length=64, window=hann_window(64))
        for c, p, q, r in zip(
            cs.coherence, cs.density_x, ref.density, cs.cross_density, strict=True
        ):
            self.assertAlmostEqual(c, 1.0, delta=1e-12)
            self.assertAlmostEqual(p / q, 1.0, delta=1e-12)
            self.assertAlmostEqual(r.real / q, 1.0, delta=1e-12)
            self.assertAlmostEqual(r.imag / q, 0.0, delta=1e-12)
        self.assertEqual(cs.n_segments, 8)
        self.assertEqual(cs.dof, 16.0)

    def test_independent_noise_coherence_mean_is_one_over_k(self) -> None:
        """Independent white noise: mean coherence is ``1 / K`` within 4 MCSE.

        For independent Gaussian records and ``K`` rectangular segments each
        interior bin's coherence is Beta(1, K - 1), mean ``1 / K`` and
        variance ``(K - 1) / (K^2 (K + 1))``; the bins are independent.
        """
        k = 32
        length = 128
        rng = random.Random(2024)
        x = [rng.gauss(0.0, 1.0) for _ in range(k * length)]
        y = [rng.gauss(0.0, 1.0) for _ in range(k * length)]
        cs = cross_spectrum(x, y, 1.0, segment_length=length)
        interior = cs.coherence[1 : (length - 1) // 2 + 1]
        mean = statistics.fmean(interior)
        sd = math.sqrt((k - 1) / (k * k * (k + 1)))
        mcse = sd / math.sqrt(len(interior))
        self.assertLess(abs(mean - 1.0 / k), 4.0 * mcse)

    def test_known_delay_gives_phase(self) -> None:
        """A delay of 3 samples of an on-bin sinusoid has phase ``-2 pi k d / L``."""
        length, bin_k, delay = 64, 5, 3
        x = [math.cos(2.0 * math.pi * bin_k * n / length) for n in range(512)]
        y = [math.cos(2.0 * math.pi * bin_k * (n - delay) / length) for n in range(512)]
        cs = cross_spectrum(x, y, 1.0, segment_length=length)
        expected = -2.0 * math.pi * bin_k * delay / length
        self.assertAlmostEqual(cs.phase[bin_k], expected, delta=1e-12)
        self.assertAlmostEqual(cs.coherence[bin_k], 1.0, delta=1e-12)

    def test_zero_denominators_and_single_segment_are_nan(self) -> None:
        """A zero record or a single segment gives nan coherence, not an error."""
        rng = random.Random(1)
        y = [rng.gauss(0.0, 1.0) for _ in range(128)]
        cs = cross_spectrum([0.0] * 128, y, 1.0, segment_length=32)
        self.assertTrue(all(math.isnan(c) for c in cs.coherence))
        self.assertTrue(all(math.isnan(p) for p in cs.phase))
        single = cross_spectrum(y, y, 1.0)
        self.assertTrue(all(math.isnan(c) for c in single.coherence))
        with self.assertRaises(ValueError):
            cross_spectrum(y, y[:-1], 1.0)


class StftTests(unittest.TestCase):
    """Short-time Fourier transform."""

    def test_fx_10_dft_frames_and_recorded_window_hop(self) -> None:
        """FX-10-DFT: each rectangular frame has ``X_0 = 64``, ``X_5 = 96``."""
        x = FX_DFT_X * 2
        res = stft(x, 64.0, 64, hop=64, window=[1.0] * 64)
        self.assertEqual(len(res.frames), 2)
        self.assertEqual(res.hop, 64)
        self.assertEqual(res.window, tuple([1.0] * 64))
        self.assertEqual(res.times, (0.5, 1.5))
        for frame in res.frames:
            self.assertAlmostEqual(frame[0].real, 64.0, delta=1e-9)
            self.assertAlmostEqual(frame[5].real, 96.0, delta=1e-9)
            self.assertAlmostEqual(abs(frame[7]), 0.0, delta=1e-9)

    def test_parseval_per_frame_and_in_total(self) -> None:
        """Frame energies obey Parseval; Hann with hop L/4 sums to 1.5 sum x^2."""
        rng = random.Random(8)
        length = 32
        x = [0.0] * length + [rng.gauss(0.0, 1.0) for _ in range(160)] + [0.0] * length
        res = stft(x, 1.0, length, hop=length // 4)
        w = res.window
        self.assertEqual(w, hann_window(length))
        total = 0.0
        for i in range(len(res.frames)):
            start = i * res.hop
            direct = sum(
                (a * b) ** 2 for a, b in zip(x[start : start + length], w, strict=True)
            )
            energy = res.frame_energy(i)
            self.assertAlmostEqual(energy, direct, delta=1e-11 * max(direct, 1.0))
            total += energy
        # periodic Hann with hop L/4: sum of w^2 over overlapping frames is 1.5
        covered = sum(v * v for v in x[: (len(res.frames) - 1) * res.hop + length])
        self.assertAlmostEqual(total / (1.5 * covered), 1.0, delta=1e-12)

    def test_overlap_add_reconstruction(self) -> None:
        """Overlap-add returns the record where the window sum is non-zero."""
        rng = random.Random(9)
        x = [rng.gauss(0.0, 1.0) for _ in range(100)]
        res = stft(x, 1.0, 16, hop=4)
        rec = res.reconstruct()
        self.assertTrue(math.isnan(rec[0]))
        for i in range(1, len(rec)):
            self.assertAlmostEqual(rec[i], x[i], delta=1e-11)

    def test_invalid_stft_arguments(self) -> None:
        """Too short a record, a zero hop and a wrong window are refused."""
        with self.assertRaises(ValueError):
            stft([1.0] * 8, 1.0, 16)
        with self.assertRaises(ValueError):
            stft([1.0] * 32, 1.0, 16, hop=0)
        with self.assertRaises(ValueError):
            stft([1.0] * 32, 1.0, 16, window=[1.0] * 8)


class MultitaperTests(unittest.TestCase):
    """Sine-taper multitaper PSD."""

    def test_sine_tapers_are_orthonormal(self) -> None:
        """``sum_n w_j(n) w_k(n) = delta_jk`` to 1e-12."""
        tapers = sine_tapers(64, 5)
        for j, a in enumerate(tapers):
            for k, b in enumerate(tapers):
                dot = sum(p * q for p, q in zip(a, b, strict=True))
                self.assertAlmostEqual(dot, 1.0 if j == k else 0.0, delta=1e-12)

    def test_white_noise_level_within_standard_error(self) -> None:
        """White noise (sigma 0.3, 100 Hz) has level ``2 sigma^2 / fs = 0.0018``."""
        rng = random.Random(77)
        n, fs, sigma = 256, 100.0, 0.3
        levels = []
        for _ in range(60):
            x = [rng.gauss(0.0, sigma) for _ in range(n)]
            est = multitaper_psd(x, fs, n_tapers=4)
            levels.append(statistics.fmean(est.density[5:120]))
        mean = statistics.fmean(levels)
        se = statistics.stdev(levels) / math.sqrt(len(levels))
        self.assertLess(abs(mean - 2.0 * sigma**2 / fs), 4.0 * se)
        self.assertEqual(est.taper_family, "sine")
        self.assertEqual(est.dof, 8.0)

    def test_sinusoid_peak_bin(self) -> None:
        """An on-bin sinusoid peaks at its bin."""
        x = [math.sin(2.0 * math.pi * 10 * i / 128) for i in range(128)]
        est = multitaper_psd(x, 128.0, n_tapers=3)
        peak = max(range(len(est.density)), key=lambda i: est.density[i])
        self.assertEqual(peak, 10)

    def test_invalid_taper_count(self) -> None:
        """A taper count outside ``[1, N // 2]`` is refused."""
        with self.assertRaises(ValueError):
            sine_tapers(16, 0)
        with self.assertRaises(ValueError):
            sine_tapers(16, 9)
        with self.assertRaises(ValueError):
            multitaper_psd([1.0, 2.0, 3.0, 4.0, 5.0], 1.0, detrend="linear")


class AllanIntervalTests(unittest.TestCase):
    """Chi-square intervals, degrees of freedom and noise identification."""

    def test_chi_square_interval_quantiles_recomputed(self) -> None:
        """Limits equal ``s sqrt(edf / q)`` with elementary quantiles (edf 2 and 4)."""
        s, c = 0.0916, 0.9
        for dof in (2, 4):
            lo, hi = allan_confidence_interval(s, float(dof), c)
            q_hi = _chi2_quantile_bisect(0.5 * (1.0 + c), dof)
            q_lo = _chi2_quantile_bisect(0.5 * (1.0 - c), dof)
            self.assertAlmostEqual(lo / (s * math.sqrt(dof / q_hi)), 1.0, delta=1e-9)
            self.assertAlmostEqual(hi / (s * math.sqrt(dof / q_lo)), 1.0, delta=1e-9)
        # edf 2: q = -2 ln(1 - p), a closed form
        lo2, hi2 = allan_confidence_interval(s, 2.0, c)
        self.assertAlmostEqual(
            hi2, s * math.sqrt(1.0 / -math.log(0.5 * (1.0 + c))), delta=1e-12
        )
        self.assertAlmostEqual(
            lo2, s * math.sqrt(1.0 / -math.log(0.5 * (1.0 - c))), delta=1e-12
        )

    def test_edf_formulas_of_table_5(self) -> None:
        """Each Table 5 expression recomputed for ``N = 1001``, ``m = 10`` and 1."""
        n = 1001
        for m in (1, 10):
            wpm = (n + 1) * (n - 2 * m) / (2 * (n - m))
            fpm = math.exp(
                math.sqrt(
                    math.log((n - 1) / (2 * m)) * math.log((2 * m + 1) * (n - 1) / 4)
                )
            )
            wfm = (
                (3 * (n - 1) / (2 * m) - 2 * (n - 2) / n) * 4 * m * m / (4 * m * m + 5)
            )
            ffm = (
                2 * (n - 2) ** 2 / (2.3 * n - 4.9)
                if m == 1
                else 5 * n * n / (4 * m * (n + 3 * m))
            )
            rwfm = (
                (n - 2)
                / m
                * ((n - 1) ** 2 - 3 * m * (n - 1) + 4 * m * m)
                / (n - 3) ** 2
            )
            for alpha, want in ((2, wpm), (1, fpm), (0, wfm), (-1, ffm), (-2, rwfm)):
                self.assertAlmostEqual(allan_edf(n, m, alpha) / want, 1.0, delta=1e-12)
        with self.assertRaises(ValueError):
            allan_edf(1001, 10, 3)
        with self.assertRaises(ValueError):
            allan_edf(10, 5, 0)

    def test_white_fm_edf_against_monte_carlo(self) -> None:
        """White FM: ``Var(OAVAR) / E^2 = 2 / edf`` within 4 standard errors."""
        rng = random.Random(31)
        n_y, runs = 200, 400
        for m in (1, 4):
            vals = []
            for _ in range(runs):
                y = [rng.gauss(0.0, 1.0) for _ in range(n_y)]
                vals.append(stability_estimate(y, 1.0, m, "oavar").variance)
            mean = statistics.fmean(vals)
            var = statistics.variance(vals)
            m4 = statistics.fmean((v - mean) ** 4 for v in vals)
            se_var = math.sqrt(max(m4 - var * var, 0.0) / runs)
            edf = allan_edf(n_y + 1, m, 0)
            expected = 2.0 * mean * mean / edf
            self.assertLess(abs(var - expected), 4.0 * se_var, msg=f"m={m}")

    def test_fx_10_sp1065_suites_interval_and_noise_id(self) -> None:
        """FX-10-SP1065-SUITES: OADEV(m=10) = 0.09159953, white FM, interval."""
        y = _suite_1000()
        res = allan_deviation_interval(y, 1.0, 10)
        self.assertAlmostEqual(res.deviation, 0.09159953, delta=0.5e-8)
        self.assertEqual(res.alpha, 0)
        self.assertEqual(res.alpha_source, "lag1")
        self.assertEqual(res.n_phase, 1001)
        self.assertAlmostEqual(res.edf, allan_edf(1001, 10, 0), delta=1e-12)
        self.assertLess(res.lower, res.deviation)
        self.assertGreater(res.upper, res.deviation)
        lo, hi = allan_confidence_interval(res.deviation, res.edf, res.confidence)
        self.assertEqual((lo, hi), (res.lower, res.upper))
        given = allan_deviation_interval(y, 1.0, 10, alpha=0)
        self.assertEqual(given.alpha_source, "given")
        # SP 1065 Table 10: white FM (alpha 0) has r1 = 0, so delta = 0, p = 0
        found = identify_noise_lag1(y)
        self.assertEqual((found.d, found.alpha, found.noise_type), (0, 0, "W FM"))
        self.assertLess(abs(found.p), 0.2)

    def test_lag1_identifies_pure_noise_types(self) -> None:
        """White FM, random walk FM and white PM give alpha 0, -2 and 2 (Table 10)."""
        rng = random.Random(4)
        n = 4096
        white = [rng.gauss(0.0, 1.0) for _ in range(n)]
        walk = []
        acc = 0.0
        for v in white:
            acc += v
            walk.append(acc)
        phase = [rng.gauss(0.0, 1.0) for _ in range(n + 1)]
        wpm = [phase[i + 1] - phase[i] for i in range(n)]
        w = identify_noise_lag1(white)
        self.assertEqual((w.alpha, w.d), (0, 0))
        r = identify_noise_lag1(walk)
        self.assertEqual((r.alpha, r.d, r.noise_type), (-2, 1, "RW FM"))
        self.assertAlmostEqual(r.p, -2.0, delta=0.2)
        p = identify_noise_lag1(wpm)
        self.assertEqual((p.alpha, p.d, p.noise_type), (2, 0, "W PM"))
        self.assertAlmostEqual(p.p, 2.0, delta=0.2)

    def test_noise_identification_refusals(self) -> None:
        """Constant or too-short data and bad differencing limits are refused."""
        with self.assertRaises(ValueError):
            identify_noise_lag1([1.0] * 10)
        with self.assertRaises(ValueError):
            identify_noise_lag1([1.0, 2.0])
        with self.assertRaises(ValueError):
            identify_noise_lag1([1.0, 2.0, 4.0], dmin=3, dmax=1)
        with self.assertRaises(ValueError):
            allan_confidence_interval(1.0, 4.0, 1.5)


class SecondOrderTests(unittest.TestCase):
    """Second-order sensor responses (closed forms, no fixture)."""

    def test_overshoot_and_final_value(self) -> None:
        """Peak at ``pi / wd`` is ``K (1 + exp(-pi zeta / sqrt(1 - zeta^2)))``."""
        for zeta in (0.2, 0.5, 0.8):
            s = SecondOrderSensor(12.0, zeta, gain=2.5)
            wd = 12.0 * math.sqrt(1.0 - zeta * zeta)
            peak = s.step_response(math.pi / wd)
            want = 2.5 * (1.0 + math.exp(-math.pi * zeta / math.sqrt(1.0 - zeta**2)))
            self.assertAlmostEqual(peak / want, 1.0, delta=1e-12)
            self.assertAlmostEqual(s.overshoot(), want / 2.5 - 1.0, delta=1e-12)
            self.assertAlmostEqual(s.step_response(50.0), 2.5, delta=1e-12)
        self.assertEqual(SecondOrderSensor(1.0, 2.0).overshoot(), 0.0)
        self.assertEqual(SecondOrderSensor(1.0, 0.5).step_response(-1.0), 0.0)

    def test_step_satisfies_the_ode_in_each_regime(self) -> None:
        """``z'' + 2 zeta wn z' + wn^2 z = K wn^2`` by central differences."""
        wn, h, t0 = 7.0, 1e-4, 0.37
        for zeta in (0.3, 1.0, 2.0):
            s = SecondOrderSensor(wn, zeta, gain=1.5)
            z0 = s.step_response(t0)
            zp = (s.step_response(t0 + h) - s.step_response(t0 - h)) / (2.0 * h)
            zpp = (s.step_response(t0 + h) - 2.0 * z0 + s.step_response(t0 - h)) / (
                h * h
            )
            residual = zpp + 2.0 * zeta * wn * zp + wn * wn * z0 - 1.5 * wn * wn
            self.assertLess(abs(residual), 2e-3 * wn * wn * 1.5)
        self.assertEqual(SecondOrderSensor(wn, 0.3).regime, "underdamped")
        self.assertEqual(SecondOrderSensor(wn, 1.0).regime, "critical")
        self.assertEqual(SecondOrderSensor(wn, 2.0).regime, "overdamped")

    def test_step_is_continuous_across_critical_damping(self) -> None:
        """The three regimes agree at ``zeta = 1 -+ 1e-6`` within 5e-6."""
        crit = SecondOrderSensor(9.0, 1.0)
        for zeta in (1.0 - 1e-6, 1.0 + 1e-6):
            near = SecondOrderSensor(9.0, zeta)
            for t in (0.05, 0.2, 0.7):
                self.assertLess(
                    abs(near.step_response(t) - crit.step_response(t)), 5e-6
                )

    def test_frequency_response_closed_forms(self) -> None:
        """DC gain K; at ``wn`` gain ``K / (2 zeta)`` and phase ``-pi / 2``."""
        wn = 2.0 * math.pi * 4.0
        for zeta in (0.1, math.sqrt(0.5), 1.0, 3.0):
            s = SecondOrderSensor(wn, zeta, gain=2.0)
            self.assertAlmostEqual(abs(s.frequency_response(0.0)), 2.0, delta=1e-12)
            h = s.frequency_response(4.0)
            self.assertAlmostEqual(abs(h) / (2.0 / (2.0 * zeta)), 1.0, delta=1e-12)
            self.assertAlmostEqual(cmath.phase(h), -math.pi / 2.0, delta=1e-12)
            for f in (0.5, 3.0, 11.0):
                r = f / 4.0
                want = 2.0 / math.sqrt((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)
                self.assertAlmostEqual(
                    abs(s.frequency_response(f)) / want, 1.0, delta=1e-12
                )
        flat = SecondOrderSensor(wn, math.sqrt(0.5))
        self.assertAlmostEqual(abs(flat.frequency_response(4.0)) ** 2, 0.5, delta=1e-12)
        with self.assertRaises(ValueError):
            flat.frequency_response(-1.0)

    def test_sinusoid_error_against_rk4_steady_state(self) -> None:
        """The steady-state amplitude and lag match an RK4 integration of the ODE."""
        wn, zeta, f = 2.0 * math.pi * 5.0, 0.4, 3.0
        s = SecondOrderSensor(wn, zeta, gain=1.0)
        w = 2.0 * math.pi * f
        dt = 1e-3

        def deriv(t: float, z: float, v: float) -> tuple[float, float]:
            """Return ``(z', v')`` of the sensor driven by ``sin(w t)``.

            Args:
                t: Time.
                z: Output.
                v: Output derivative.

            Returns:
                The state derivative.

            References:
                [EQ-MEAS-SIG-015]. The defining ordinary differential equation.

            """
            return v, wn * wn * math.sin(w * t) - 2.0 * zeta * wn * v - wn * wn * z

        z = v = 0.0
        a_s = b_c = 0.0
        steps = 6000
        for i in range(steps):
            t = i * dt
            if i >= 5000:
                a_s += z * math.sin(w * t)
                b_c += z * math.cos(w * t)
            k1 = deriv(t, z, v)
            k2 = deriv(t + dt / 2, z + dt / 2 * k1[0], v + dt / 2 * k1[1])
            k3 = deriv(t + dt / 2, z + dt / 2 * k2[0], v + dt / 2 * k2[1])
            k4 = deriv(t + dt, z + dt * k3[0], v + dt * k3[1])
            z += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
            v += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        a_s *= 2.0 / 1000
        b_c *= 2.0 / 1000
        amp = math.hypot(a_s, b_c)
        phase = math.atan2(b_c, a_s)
        err = s.sinusoid_error(f, amplitude=1.0)
        self.assertAlmostEqual(amp / err.gain, 1.0, delta=1e-5)
        self.assertAlmostEqual(phase, err.phase, delta=1e-5)
        h = s.frequency_response(f)
        self.assertAlmostEqual(err.relative_error, abs(h - 1.0), delta=1e-12)
        self.assertAlmostEqual(err.error_amplitude, abs(h - 1.0), delta=1e-12)
        self.assertAlmostEqual(err.gain_ratio, abs(h), delta=1e-12)
        double = s.sinusoid_error(f, amplitude=2.0)
        self.assertAlmostEqual(double.error_amplitude, 2.0 * abs(h - 1.0), delta=1e-12)

    def test_zoh_discretization_reproduces_the_exact_step(self) -> None:
        """Held-step samples equal the closed-form step response to 1e-12."""
        dt, n = 0.01, 100
        for zeta in (0.3, 1.0, 2.0):
            s = SecondOrderSensor(10.0, zeta, gain=1.5)
            out = s.zoh(dt).run([1.0] * n)
            self.assertEqual(len(out), n + 1)
            self.assertEqual(out[0], 0.0)
            for k in (1, 7, 50, 100):
                want = s.step_response(k * dt)
                self.assertAlmostEqual(out[k], want, delta=1e-12)

    def test_invalid_sensor_parameters(self) -> None:
        """Non-positive parameters and sampling interval are refused."""
        with self.assertRaises(ValueError):
            SecondOrderSensor(0.0, 0.5)
        with self.assertRaises(ValueError):
            SecondOrderSensor(1.0, -0.1)
        with self.assertRaises(ValueError):
            SecondOrderSensor(1.0, 0.5).zoh(0.0)


if __name__ == "__main__":
    unittest.main()
