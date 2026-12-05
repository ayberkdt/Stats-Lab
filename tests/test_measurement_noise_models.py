"""Tests for instrument noise models, drift, jitter, dither and the chain.

The work package has no further fixtures than FX-04-ADC and
FX-04-QUANT-AVERAGING (covered in ``test_measurement_instruments.py``), so
every expected number here is an analytic closed form recomputed in the
test at relative 1e-12, or a seeded Monte Carlo check within a few Monte
Carlo standard errors against such a closed form. Monte Carlo is never an
expected value.

References:
    [EQ-MEAS-NOISE-001], [EQ-MEAS-NOISE-002], [EQ-MEAS-NOISE-003],
    [EQ-MEAS-NOISE-004], [EQ-MEAS-NOISE-005], [EQ-MEAS-NOISE-006].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest

from uncertis.measurement import (
    AccuracyStatement,
    AffineResponse,
    ClipStage,
    Dither,
    DriftStage,
    FlickerApproximation,
    GaussianQuantizedChain,
    GaussMarkov,
    InstrumentSpec,
    LinearDrift,
    MeasurementChain,
    NoiseStage,
    PolynomialResponse,
    Quantizer,
    QuantizeStage,
    RandomWalk,
    ResponseStage,
    WhiteNoise,
    dither_moments,
    dithered_reading,
    jitter_variance_first_order,
    sample_with_jitter,
    sinusoid_jitter_mse,
)
from uncertis.measurement.signal.signal import (
    hann_window,
    stability_estimate,
    welch_psd,
)


class Close(unittest.TestCase):
    """Relative comparison helper."""

    def close(self, a: float, b: float, rel: float = 1e-12, abs_: float = 0.0) -> None:
        """Assert ``|a - b| <= rel |b| + abs_``.

        Args:
            a: Computed value.
            b: Expected value.
            rel: Relative tolerance.
            abs_: Absolute tolerance.

        References:
            [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(a - b), rel * abs(b) + abs_, msg=f"{a} vs {b}")

    def within_mcse(
        self, mean: float, expected: float, se: float, k: float = 4.5
    ) -> None:
        """Assert ``|mean - expected| <= k se``.

        Args:
            mean: Monte Carlo mean.
            expected: Closed-form value.
            se: Monte Carlo standard error.
            k: Number of standard errors allowed.

        References:
            [EQ-MEAS-NOISE-001]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(abs(mean - expected), k * se, msg=f"{mean} vs {expected}")


class TestGaussMarkov(Close):
    """First-order Gauss-Markov noise [EQ-MEAS-NOISE-001]."""

    def test_closed_form_moments(self) -> None:
        """Autocovariance, innovation variance and the stationary balance."""
        gm = GaussMarkov(2.0, 8.0)
        dt = 0.5
        phi = math.exp(-dt / 8.0)
        self.close(gm.phi(dt), phi)
        for lag in (0, 1, 7, -3):
            self.close(gm.autocovariance(lag, dt), 4.0 * phi ** abs(lag))
        # stationary variance: phi^2 sigma^2 + innovation variance = sigma^2
        self.close(phi * phi * 4.0 + gm.innovation_sd(dt) ** 2, 4.0)
        # short step: expm1 keeps the innovation variance accurate
        tiny = gm.innovation_sd(1e-9) ** 2
        self.close(tiny, 4.0 * 2e-9 / 8.0, rel=1e-6)

    def test_psd_integrates_to_variance(self) -> None:
        """The sampled one-sided PSD integrates to sigma^2 over [0, fs/2]."""
        gm = GaussMarkov(1.5, 5.0)
        dt = 1.0
        n = 20000
        h = 0.5 / n
        total = 0.5 * (gm.psd(0.0, dt) + gm.psd(0.5, dt))
        total += sum(gm.psd(i * h, dt) for i in range(1, n))
        self.close(total * h, 1.5**2, rel=1e-6)

    def test_psd_continuous_limit(self) -> None:
        """For dt << tau the sampled PSD equals 4 sigma^2 tau / (1 + w^2)."""
        gm = GaussMarkov(1.0, 3.0)
        f = 1.0 / (2.0 * math.pi * 3.0)
        self.close(gm.psd(f, 1e-6), gm.continuous_psd(f), rel=1e-5)
        self.close(gm.continuous_psd(f), 2.0 * 1.0 * 3.0)  # half of the plateau
        self.close(gm.continuous_psd(0.0), 4.0 * 3.0)

    def test_variance_and_autocorrelation_monte_carlo(self) -> None:
        """Independent stationary records: variance and lag correlations."""
        gm = GaussMarkov(1.3, 6.0)
        rng = random.Random(11)
        records = 6000
        data = [gm.simulate(11, 1.0, rng) for _ in range(records)]
        var0 = sum(r[0] ** 2 for r in data) / records
        self.within_mcse(var0, 1.3**2, 1.3**2 * math.sqrt(2.0 / records))
        for lag in (1, 5, 10):
            prods = [r[0] * r[lag] for r in data]
            expect = gm.autocovariance(lag, 1.0)
            se = statistics.stdev(prods) / math.sqrt(records)
            self.within_mcse(statistics.fmean(prods), expect, se)

    def test_initial_state_decays_with_phi(self) -> None:
        """An explicit initial state at a reset decays as phi^k on average."""
        gm = GaussMarkov(1.0, 4.0)
        rng = random.Random(3)
        records = 6000
        data = [gm.simulate(6, 1.0, rng, initial=2.0) for _ in range(records)]
        self.assertTrue(all(r[0] == 2.0 for r in data))
        phi = gm.phi(1.0)
        for k in (1, 3, 5):
            vals = [r[k] for r in data]
            expect = 2.0 * phi**k
            se = statistics.stdev(vals) / math.sqrt(records)
            self.within_mcse(statistics.fmean(vals), expect, se)
            # conditional variance sigma^2 (1 - phi^(2k))
            self.within_mcse(
                statistics.pvariance(vals),
                1.0 - phi ** (2 * k),
                (1.0 - phi ** (2 * k)) * math.sqrt(2.0 / records),
            )

    def test_psd_matches_welch(self) -> None:
        """A long record's Welch PSD matches the discrete closed form."""
        gm = GaussMarkov(2.0, 8.0)
        length = 256
        x = gm.simulate(2**15, 1.0, random.Random(0))
        est = welch_psd(
            x, 1.0, segment_length=length, window=hann_window(length), detrend="mean"
        )
        for lo, hi in ((0.002, 0.03), (0.05, 0.15), (0.25, 0.5)):
            sel = [
                (f, d)
                for f, d in zip(est.frequencies, est.density, strict=True)
                if lo <= f < hi
            ]
            num = statistics.fmean(d for _, d in sel)
            theory = statistics.fmean(gm.psd(f, 1.0) for f, _ in sel)
            self.assertLess(abs(num / theory - 1.0), 0.12)

    def test_validation(self) -> None:
        """Non-positive parameters and sampling intervals are refused."""
        with self.assertRaises(ValueError):
            GaussMarkov(0.0, 1.0)
        with self.assertRaises(ValueError):
            GaussMarkov(1.0, -1.0)
        with self.assertRaises(ValueError):
            GaussMarkov(1.0, 1.0).phi(0.0)
        with self.assertRaises(ValueError):
            GaussMarkov(1.0, 1.0).simulate(-1, 1.0, random.Random(0))


class TestWhiteNoise(Close):
    """White noise level and Allan variance [EQ-MEAS-NOISE-001]."""

    def test_psd_level(self) -> None:
        """One-sided level 2 sigma^2 dt, as in the Welch convention."""
        wn = WhiteNoise(0.3)
        self.close(wn.psd(1.0, 0.01), 2.0 * 0.09 * 0.01)

    def test_psd_matches_welch(self) -> None:
        """Welch level of a simulated record matches 2 sigma^2 / fs."""
        wn = WhiteNoise(0.3)
        x = wn.simulate(2**14, 0.01, random.Random(1))
        est = welch_psd(x, 100.0, segment_length=128)
        inner = est.density[1:-1]
        self.assertLess(abs(statistics.fmean(inner) / wn.psd(1.0, 0.01) - 1.0), 0.04)

    def test_allan_variance_is_sigma_squared_over_m(self) -> None:
        """Expected two-sample variance of white values is sigma^2 / m."""
        wn = WhiteNoise(1.0)
        m = 10
        for estimator in ("avar", "oavar"):
            vals = [
                stability_estimate(
                    wn.simulate(2000, 1.0, random.Random(s)), 1.0, m, estimator
                ).variance
                for s in range(60)
            ]
            se = statistics.stdev(vals) / math.sqrt(len(vals))
            self.within_mcse(statistics.fmean(vals), 1.0 / m, se)


class TestRandomWalkAndDrift(Close):
    """Random walk and linear drift [EQ-MEAS-NOISE-002]."""

    def test_variance_grows_linearly(self) -> None:
        """Var[x(t) - x(0)] = q t at several lags."""
        q, dt = 0.7, 0.25
        rw = RandomWalk(q)
        rng = random.Random(21)
        records = 6000
        data = [rw.simulate(41, dt, rng) for _ in range(records)]
        for k in (4, 16, 40):
            diffs = [r[k] - r[0] for r in data]
            expect = q * k * dt
            self.close(rw.variance(k * dt), expect)
            self.within_mcse(
                statistics.pvariance(diffs), expect, expect * math.sqrt(2.0 / records)
            )
            self.within_mcse(
                statistics.fmean(diffs),
                0.0,
                math.sqrt(expect / records),
            )

    def test_initial_value_is_kept(self) -> None:
        """The state at the reset boundary is the first sample."""
        x = RandomWalk(1.0).simulate(5, 1.0, random.Random(0), initial=3.5)
        self.assertEqual(x[0], 3.5)

    def test_psd_continuous_limit(self) -> None:
        """The sampled PSD tends to q / (2 pi^2 f^2) for f dt << 1."""
        rw = RandomWalk(0.5)
        f = 0.2
        self.close(rw.psd(f, 1e-4), rw.continuous_psd(f), rel=1e-6)
        self.close(rw.continuous_psd(f), 0.5 / (2.0 * math.pi**2 * f * f))
        with self.assertRaises(ValueError):
            rw.psd(0.0, 1.0)

    def test_psd_matches_welch_and_slope(self) -> None:
        """Welch PSD of a walk matches the closed form; the slope is -2."""
        rw = RandomWalk(0.5)
        length = 256
        x = rw.simulate(2**15, 1.0, random.Random(0))
        est = welch_psd(
            x, 1.0, segment_length=length, window=hann_window(length), detrend="mean"
        )
        for lo, hi in ((0.02, 0.06), (0.06, 0.15), (0.2, 0.5)):
            sel = [
                (f, d)
                for f, d in zip(est.frequencies, est.density, strict=True)
                if lo <= f < hi
            ]
            num = statistics.fmean(d for _, d in sel)
            theory = statistics.fmean(rw.psd(f, 1.0) for f, _ in sel)
            self.assertLess(abs(num / theory - 1.0), 0.12)
        slope = math.log(rw.psd(0.02, 1.0) / rw.psd(0.002, 1.0)) / math.log(10.0)
        self.assertLess(abs(slope + 2.0), 1e-3)

    def test_linear_drift_exact(self) -> None:
        """d(t) = initial + rate t at the sample instants."""
        d = LinearDrift(0.02, initial=1.5)
        series = d.series(5, 0.5)
        for k, v in enumerate(series):
            self.close(v, 1.5 + 0.02 * k * 0.5)
        self.close(d.value(10.0), 1.7)

    def test_linear_drift_allan_variance(self) -> None:
        """A linear frequency drift D gives avar = D^2 tau^2 / 2 exactly."""
        drift = 3e-3
        tau0 = 2.0
        y = [drift * (k + 0.5) * tau0 for k in range(400)]
        for m in (1, 4, 10):
            tau = m * tau0
            for estimator in ("avar", "oavar"):
                est = stability_estimate(y, tau0, m, estimator)
                self.close(est.variance, drift**2 * tau**2 / 2.0, rel=1e-9)

    def test_validation(self) -> None:
        """Non-positive intensity and negative time are refused."""
        with self.assertRaises(ValueError):
            RandomWalk(0.0)
        with self.assertRaises(ValueError):
            RandomWalk(1.0).variance(-1.0)


class TestFlicker(Close):
    """Flicker noise by a sum of Gauss-Markov terms [EQ-MEAS-NOISE-003]."""

    def test_term_bookkeeping(self) -> None:
        """Each term has variance level ln r; corners are log-spaced."""
        fl = FlickerApproximation(2.0, 1e-3, 1e-1)
        ratio = 10.0**0.5
        self.close(fl.term_variance, 2.0 * math.log(ratio))
        corners = fl.corner_frequencies
        self.close(corners[0], 1e-3 / 10**1.5)
        self.assertGreaterEqual(corners[-1], 1e-1 * 10**1.5 * (1.0 - 1e-9))
        for a, b in zip(corners, corners[1:], strict=False):
            self.close(b / a, ratio)
        self.close(fl.variance, len(corners) * fl.term_variance)
        self.assertEqual(len(fl.terms), len(corners))

    def test_stated_accuracy(self) -> None:
        """The default parameters stay within 1.1 percent of level / f."""
        fl = FlickerApproximation(1.0, 1e-3, 1e-1)
        err = fl.max_relative_error()
        self.assertLess(err, 0.011)
        # independent evaluation of S(f) f at the geometric mid-band
        f = 1e-2
        s = sum(
            4.0 * t.sigma**2 * t.tau / (1.0 + (2.0 * math.pi * f * t.tau) ** 2)
            for t in fl.terms
        )
        self.assertLess(abs(s * f - 1.0), err + 1e-12)

    def test_accuracy_improves_with_margin_and_is_reported(self) -> None:
        """More margin lowers the error; too little margin is visible."""
        errs = [
            FlickerApproximation(1.0, 1e-3, 1e-1, margin_decades=m).max_relative_error()
            for m in (0.5, 1.0, 1.5, 2.0)
        ]
        self.assertEqual(errs, sorted(errs, reverse=True))
        self.assertGreater(errs[0], 0.05)

    def test_level_scales_psd(self) -> None:
        """The PSD is linear in the level."""
        a = FlickerApproximation(1.0, 1e-3, 1e-1).continuous_psd(0.01)
        b = FlickerApproximation(3.0, 1e-3, 1e-1).continuous_psd(0.01)
        self.close(b, 3.0 * a)

    def test_psd_slope_minus_one(self) -> None:
        """The sampled model has slope -1 between 2e-3 and 2e-2."""
        fl = FlickerApproximation(1.0, 1e-3, 1e-2)
        slope = math.log(fl.psd(2e-2, 1.0) / fl.psd(2e-3, 1.0)) / math.log(10.0)
        self.assertLess(abs(slope + 1.0), 0.03)

    def test_psd_matches_welch(self) -> None:
        """Welch band means of a simulated record match the sampled model."""
        fl = FlickerApproximation(1.0, 1e-3, 1e-1)
        length = 1024
        x = fl.simulate(2**16, 1.0, random.Random(5))
        est = welch_psd(
            x, 1.0, segment_length=length, window=hann_window(length), detrend="mean"
        )
        for lo, hi in ((2e-3, 6e-3), (6e-3, 2e-2), (2e-2, 6e-2)):
            sel = [
                (f, d)
                for f, d in zip(est.frequencies, est.density, strict=True)
                if lo <= f < hi
            ]
            num = statistics.fmean(d for _, d in sel)
            theory = statistics.fmean(fl.psd(f, 1.0) for f, _ in sel)
            self.assertLess(abs(num / theory - 1.0), 0.15)

    def test_total_variance_monte_carlo(self) -> None:
        """The first sample of independent records has the total variance."""
        fl = FlickerApproximation(1.0, 1e-3, 1e-1)
        rng = random.Random(8)
        records = 5000
        first = [fl.simulate(1, 1.0, rng)[0] for _ in range(records)]
        self.within_mcse(
            statistics.pvariance(first),
            fl.variance,
            fl.variance * math.sqrt(2.0 / records),
        )

    def test_allan_variance_is_flat_at_2_ln2_level(self) -> None:
        """Flicker FM gives avar = 2 ln 2 h; simulation matches the model."""
        fl = FlickerApproximation(1.0, 1e-4, 3e-3)

        def model_avar(tau: float) -> float:
            """Integrate 2 S(f) sin^4(pi f tau) / (pi f tau)^2 over ln f.

            References:
                [EQ-MEAS-NOISE-003]. No mathematical equation is evaluated.

            """
            a, b, n = math.log(1e-9), math.log(40.0), 4000
            h = (b - a) / n
            total = 0.0
            for i in range(n + 1):
                f = math.exp(a + i * h)
                w = math.pi * f * tau
                g = f * fl.continuous_psd(f) * 2.0 * math.sin(w) ** 4 / (w * w)
                total += g * (1 if i in (0, n) else (4 if i % 2 else 2))
            return total * h / 3.0

        for m in (32, 64):
            theory = model_avar(float(m))
            # the approximation is within a few percent of the flat 2 ln 2 level
            self.assertLess(abs(theory / (2.0 * math.log(2.0)) - 1.0), 0.05)
            vals = [
                stability_estimate(
                    fl.simulate(4096, 1.0, random.Random(100 + s)), 1.0, m, "oavar"
                ).variance
                for s in range(10)
            ]
            se = statistics.stdev(vals) / math.sqrt(len(vals))
            self.within_mcse(statistics.fmean(vals), theory, se)

    def test_validation(self) -> None:
        """Invalid band and term counts are refused."""
        with self.assertRaises(ValueError):
            FlickerApproximation(1.0, 1e-1, 1e-2)
        with self.assertRaises(ValueError):
            FlickerApproximation(1.0, 1e-3, 1e-1, terms_per_decade=0)
        with self.assertRaises(ValueError):
            FlickerApproximation(-1.0, 1e-3, 1e-1)


class TestJitter(Close):
    """Timing jitter [EQ-MEAS-NOISE-004]."""

    def test_first_order_variance_of_a_sinusoid(self) -> None:
        """Error variance = (dx/dt)^2 sigma_t^2 at a fixed phase."""
        amp, omega, sigma = 2.0, 3.0, 0.004
        t = 0.37
        slope = amp * omega * math.cos(omega * t)
        n = 200000
        rng = random.Random(4)
        x0 = amp * math.sin(omega * t)
        err = [
            amp * math.sin(omega * (t + rng.gauss(0.0, sigma))) - x0 for _ in range(n)
        ]
        expect = jitter_variance_first_order(slope, sigma)
        self.close(expect, slope**2 * sigma**2)
        self.within_mcse(statistics.pvariance(err), expect, expect * math.sqrt(2.0 / n))

    def test_sampling_function_matches_first_order(self) -> None:
        """sample_with_jitter reproduces the first-order variance."""
        sigma = 0.004
        n = 100000
        t = 0.37
        samples = sample_with_jitter(
            lambda s: 2.0 * math.sin(3.0 * s), [t] * n, sigma, random.Random(9)
        )
        slope = 6.0 * math.cos(3.0 * t)
        expect = slope**2 * sigma**2
        self.within_mcse(
            statistics.pvariance(samples), expect, expect * math.sqrt(2.0 / n)
        )

    def test_exact_mean_square_error_phase_averaged(self) -> None:
        """E[(x(t+e) - x(t))^2] = A^2 (1 - exp(-w^2 s^2 / 2)) over phase."""
        amp, omega, sigma = 1.5, 2.0, 0.4
        n = 200000
        rng = random.Random(14)
        sq = []
        for _ in range(n):
            u = rng.random() * 2.0 * math.pi
            e = rng.gauss(0.0, sigma)
            d = amp * (math.sin(u + omega * e) - math.sin(u))
            sq.append(d * d)
        expect = amp**2 * (1.0 - math.exp(-0.5 * omega**2 * sigma**2))
        self.close(sinusoid_jitter_mse(amp, omega, sigma), expect)
        se = statistics.stdev(sq) / math.sqrt(n)
        self.within_mcse(statistics.fmean(sq), expect, se)

    def test_mse_limits(self) -> None:
        """Small jitter gives A^2 w^2 s^2 / 2; large jitter gives A^2."""
        self.close(
            sinusoid_jitter_mse(2.0, 5.0, 1e-6), 4.0 * 25.0 * 1e-12 / 2.0, rel=1e-9
        )
        self.close(sinusoid_jitter_mse(2.0, 5.0, 10.0), 4.0, rel=1e-12)
        self.assertEqual(sinusoid_jitter_mse(2.0, 5.0, 0.0), 0.0)

    def test_clock_offset_and_scale(self) -> None:
        """Without jitter the signal is read at offset + scale t."""
        out = sample_with_jitter(
            lambda s: 3.0 * s + 1.0,
            [0.0, 1.0, 2.0],
            0.0,
            random.Random(0),
            offset=0.5,
            scale=1.001,
        )
        for t, v in zip((0.0, 1.0, 2.0), out, strict=True):
            self.close(v, 3.0 * (0.5 + 1.001 * t) + 1.0)

    def test_validation(self) -> None:
        """Negative jitter and a non-positive clock scale are refused."""
        with self.assertRaises(ValueError):
            jitter_variance_first_order(1.0, -1.0)
        with self.assertRaises(ValueError):
            sample_with_jitter(math.sin, [0.0], 0.1, random.Random(0), scale=0.0)


class TestDither(Close):
    """Dither and quantization bias [EQ-MEAS-NOISE-005]."""

    def test_exact_moments_non_subtractive(self) -> None:
        """RPDF: zero mean, variance h^2 f (1 - f); TPDF: h^2 / 4."""
        for step, offset in ((0.5, 0.0), (0.5, 0.37), (2.0, -1.1)):
            q = Quantizer(step, offset=offset)
            for frac in (0.0, 0.13, 0.25, 0.5, 0.77):
                x = offset + (3 + frac) * step
                r = dither_moments(q, x, Dither("rectangular"))
                self.close(r.mean_error, 0.0, abs_=1e-12 * step)
                self.close(
                    r.variance,
                    step * step * frac * (1.0 - frac),
                    abs_=1e-12 * step * step,
                )
                t = dither_moments(q, x, Dither("triangular"))
                self.close(t.mean_error, 0.0, abs_=1e-12 * step)
                self.close(t.variance, step * step / 4.0)

    def test_subtractive_error_is_uniform(self) -> None:
        """Subtractive dither: zero mean, variance h^2 / 12 at every x."""
        q = Quantizer(0.5)
        for kind in ("rectangular", "triangular"):
            m = dither_moments(q, 0.13, Dither(kind, subtractive=True))
            self.assertEqual(m.mean_error, 0.0)
            self.close(m.variance, 0.25 / 12.0)
            self.close(m.uniform_model_variance, 0.25 / 12.0)

    def test_rectangular_variance_depends_on_the_signal(self) -> None:
        """Non-subtractive RPDF does not satisfy the h^2 / 12 model."""
        q = Quantizer(1.0)
        at_code = dither_moments(q, 2.0, Dither("rectangular")).variance
        at_mid = dither_moments(q, 2.5, Dither("rectangular")).variance
        self.close(at_code, 0.0, abs_=1e-15)
        self.close(at_mid, 0.25)
        self.assertNotAlmostEqual(at_mid, 1.0 / 12.0)

    def test_undithered_constant_keeps_its_bias(self) -> None:
        """Without dither the mean of readings keeps the bias -0.3 step."""
        q = Quantizer(0.25)
        x = 4 * 0.25 + 0.3 * 0.25
        readings = [q.quantize(x).value for _ in range(100)]
        self.close(statistics.fmean(readings) - x, -0.3 * 0.25)

    def test_dither_removes_bias_monte_carlo(self) -> None:
        """Averaging dithered readings of the same constant is unbiased."""
        q = Quantizer(0.25)
        x = 4 * 0.25 + 0.3 * 0.25
        n = 40000
        for dither in (
            Dither("rectangular"),
            Dither("triangular"),
            Dither("rectangular", subtractive=True),
            Dither("triangular", subtractive=True),
        ):
            rng = random.Random(31)
            est = [dithered_reading(q, x, dither, rng).estimate for _ in range(n)]
            se = statistics.stdev(est) / math.sqrt(n)
            self.within_mcse(statistics.fmean(est), x, se)
            expect = dither_moments(q, x, dither).variance
            self.within_mcse(
                statistics.pvariance(est), expect, expect * math.sqrt(2.0 / n) * 1.2
            )

    def test_subtractive_variance_independent_of_signal_monte_carlo(self) -> None:
        """The simulated subtractive error variance is h^2 / 12 at two inputs."""
        q = Quantizer(1.0)
        n = 40000
        for x in (0.0, 0.3):
            rng = random.Random(7)
            est = [
                dithered_reading(
                    q, x, Dither("rectangular", subtractive=True), rng
                ).estimate
                for _ in range(n)
            ]
            self.within_mcse(
                statistics.pvariance(est), 1.0 / 12.0, math.sqrt(0.8 / n) / 12.0 * 1.5
            )

    def test_triangular_draw_variance(self) -> None:
        """The sum of two uniform draws has variance h^2 / 6."""
        rng = random.Random(2)
        n = 100000
        d = [Dither("triangular").draw(0.5, rng) for _ in range(n)]
        self.within_mcse(
            statistics.pvariance(d), 0.25 / 6.0, 0.25 / 6.0 * math.sqrt(2.0 / n) * 1.2
        )
        self.assertLess(max(abs(v) for v in d), 0.5)

    def test_distribution_function(self) -> None:
        """CDF endpoints, symmetry and the triangular peak."""
        for kind in ("rectangular", "triangular"):
            dth = Dither(kind)
            w = dth.half_width(0.5)
            self.assertEqual(dth.cdf(0.5, -w), 0.0)
            self.assertEqual(dth.cdf(0.5, w), 1.0)
            self.close(dth.cdf(0.5, 0.0), 0.5)
            self.close(dth.cdf(0.5, 0.1) + dth.cdf(0.5, -0.1), 1.0)

    def test_conditions_and_refusals(self) -> None:
        """The conditions are declared; a clipping quantizer is refused."""
        self.assertIn(
            "the quantizer does not saturate for any dithered input",
            Dither("rectangular").conditions,
        )
        self.assertTrue(
            any("h^2/12" in c for c in Dither("rectangular", True).conditions)
        )
        with self.assertRaises(ValueError):
            Dither("gaussian")
        with self.assertRaises(ValueError):
            dither_moments(Quantizer(1.0, code_min=-2, code_max=2), 0.0, Dither())


class TestInstrumentSpec(Close):
    """Instrument record and accuracy statement [EQ-MEAS-NOISE-006]."""

    def test_standard_uncertainty_by_distribution(self) -> None:
        """Half-width over sqrt(3), sqrt(6) and the coverage factor."""
        self.close(
            AccuracyStatement(0.3, "uniform", "certificate").standard_uncertainty(),
            0.3 / math.sqrt(3.0),
        )
        self.close(
            AccuracyStatement(0.3, "triangular", "data sheet").standard_uncertainty(),
            0.3 / math.sqrt(6.0),
        )
        self.close(
            AccuracyStatement(0.3, "normal", "report", 2.0).standard_uncertainty(), 0.15
        )

    def test_statement_needs_provenance_and_distribution(self) -> None:
        """A bare accuracy is not converted into an uncertainty."""
        with self.assertRaises(ValueError):
            AccuracyStatement(0.3, "uniform", "  ")
        with self.assertRaises(ValueError):
            AccuracyStatement(0.3, "normal", "report")
        with self.assertRaises(ValueError):
            AccuracyStatement(0.3, "bounded", "report")
        spec = InstrumentSpec("T1", (0.0, 100.0))
        self.assertIsNone(spec.accuracy_standard_uncertainty)
        self.assertIsNone(spec.resolution_standard_uncertainty)

    def test_spec_properties(self) -> None:
        """Range, resolution, environment validity and links."""
        spec = InstrumentSpec(
            "T1",
            (0.0, 100.0),
            serial_number="S-9",
            resolution=0.1,
            environment={"temperature_C": (15.0, 30.0)},
            calibration_link="CAL-2026-004",
            accuracy=AccuracyStatement(0.5, "uniform", "certificate CAL-2026-004"),
            limitations=("not for condensing humidity",),
        )
        self.assertTrue(spec.in_range(100.0))
        self.assertFalse(spec.in_range(100.1))
        self.close(spec.resolution_standard_uncertainty or 0.0, 0.1 / math.sqrt(12.0))
        self.close(spec.accuracy_standard_uncertainty or 0.0, 0.5 / math.sqrt(3.0))
        self.assertEqual(spec.environment_violations({"temperature_C": 22.0}), ())
        self.assertEqual(
            spec.environment_violations({"temperature_C": 35.0}), ("temperature_C",)
        )
        self.assertEqual(spec.environment_violations({}), ("temperature_C",))

    def test_invalid_records(self) -> None:
        """Empty id, reversed range and bad resolution are refused."""
        with self.assertRaises(ValueError):
            InstrumentSpec(" ", (0.0, 1.0))
        with self.assertRaises(ValueError):
            InstrumentSpec("a", (1.0, 0.0))
        with self.assertRaises(ValueError):
            InstrumentSpec("a", (0.0, 1.0), resolution=0.0)
        with self.assertRaises(ValueError):
            InstrumentSpec("a", (0.0, 1.0), environment={"T": (3.0, 1.0)})


class TestMeasurementChain(Close):
    """Composable chain response -> drift -> noise -> quantizer."""

    @staticmethod
    def white_chain(sigma: float = 0.4) -> MeasurementChain:
        """Return response -> white noise -> quantizer.

        Args:
            sigma: Noise standard deviation.

        Returns:
            The chain.

        References:
            [EQ-MEAS-NOISE-006]. No mathematical equation is evaluated.

        """
        return MeasurementChain(
            [
                ResponseStage(AffineResponse(2.0, 0.5)),
                NoiseStage(WhiteNoise(sigma)),
                QuantizeStage(Quantizer(1.0, code_min=-3, code_max=3)),
            ]
        )

    def test_order_is_declared_and_validated(self) -> None:
        """Stage names are exposed; a misplaced quantizer is refused."""
        chain = self.white_chain()
        self.assertEqual(chain.stage_names, ("response", "noise", "quantize"))
        quant = QuantizeStage(Quantizer(1.0))
        with self.assertRaises(ValueError):
            MeasurementChain([quant, NoiseStage(WhiteNoise(1.0))])
        with self.assertRaises(ValueError):
            MeasurementChain([quant, quant])
        with self.assertRaises(ValueError):
            MeasurementChain([])

    def test_predict_latent_is_deterministic(self) -> None:
        """Affine response and linear drift, without noise or quantizer."""
        chain = MeasurementChain(
            [
                ResponseStage(AffineResponse(2.0, 0.5)),
                DriftStage(LinearDrift(0.1)),
                NoiseStage(WhiteNoise(5.0)),
                QuantizeStage(Quantizer(1.0)),
            ]
        )
        q = [1.0, 2.0, 3.0]
        got = chain.predict_latent(q, dt=2.0)
        for k, (v, qk) in enumerate(zip(got, q, strict=True)):
            self.close(v, 2.0 * qk + 0.5 + 0.1 * k * 2.0)

    def test_simulation_is_reproducible_and_keeps_raw_codes(self) -> None:
        """Same seed, same record; saturated readings keep their status."""
        chain = self.white_chain(0.5)
        q = [0.0, 1.0, 5.0, -5.0]
        a = chain.simulate(q, 1.0, random.Random(3))
        b = chain.simulate(q, 1.0, random.Random(3))
        self.assertEqual(a.codes, b.codes)
        self.assertEqual(a.analog, b.analog)
        self.assertEqual(a.raw[2].status, "high_saturated")
        self.assertEqual(a.raw[2].code, 3)
        self.assertEqual(a.raw[3].status, "low_saturated")
        self.assertEqual(a.stage_names, chain.stage_names)

    def test_code_frequencies_match_the_gaussian_quantized_chain(self) -> None:
        """Simulated code frequencies match the exact bin probabilities."""
        sigma, q = 0.6, 0.45
        chain = self.white_chain(sigma)
        n = 30000
        res = chain.simulate([q] * n, 1.0, random.Random(17))
        exact = GaussianQuantizedChain(
            AffineResponse(2.0, 0.5), sigma, Quantizer(1.0, code_min=-3, code_max=3)
        ).code_probabilities(q)
        codes = res.codes
        for code, p in exact.items():
            freq = codes.count(code) / n
            se = math.sqrt(p * (1.0 - p) / n)
            self.within_mcse(freq, p, se, k=5.0)

    def test_exact_likelihood_matches_the_gaussian_chain(self) -> None:
        """A drift-free white chain reproduces GaussianQuantizedChain."""
        chain = self.white_chain(0.4)
        self.assertTrue(chain.capabilities["exact_likelihood"])
        ref = GaussianQuantizedChain(
            AffineResponse(2.0, 0.5), 0.4, Quantizer(1.0, code_min=-3, code_max=3)
        )
        q = [0.1, 0.4, 0.45, 1.2, 5.0]
        codes = [0, 1, 1, 3, 3]
        expect = sum(ref.log_likelihood([c], v) for c, v in zip(codes, q, strict=True))
        self.close(chain.log_likelihood(codes, q), expect)

    def test_likelihood_with_deterministic_drift(self) -> None:
        """Deterministic drift shifts the analog mean exactly."""
        quant = Quantizer(1.0)
        chain = MeasurementChain(
            [
                ResponseStage(AffineResponse(1.0)),
                DriftStage(LinearDrift(0.2)),
                NoiseStage(WhiteNoise(0.7)),
                QuantizeStage(quant),
            ]
        )
        q = [0.0, 0.0, 0.0]
        codes = [0, 0, 1]
        expect = sum(
            quant.log_likelihood([c], 0.2 * k, 0.7) for k, c in enumerate(codes)
        )
        self.close(chain.log_likelihood(codes, q), expect)

    def test_no_exact_likelihood_when_conditions_fail(self) -> None:
        """Coloured noise, dither and a clip after noise are refused."""
        quant = Quantizer(1.0)
        cases = [
            [NoiseStage(GaussMarkov(1.0, 5.0)), QuantizeStage(quant)],
            [NoiseStage(RandomWalk(1.0)), QuantizeStage(quant)],
            [NoiseStage(WhiteNoise(1.0)), QuantizeStage(quant, Dither())],
            [NoiseStage(WhiteNoise(1.0)), ClipStage(-1.0, 1.0), QuantizeStage(quant)],
            [
                NoiseStage(WhiteNoise(1.0)),
                NoiseStage(WhiteNoise(1.0)),
                QuantizeStage(quant),
            ],
            [ResponseStage(AffineResponse(1.0))],
        ]
        for stages in cases:
            chain = MeasurementChain(stages)
            self.assertFalse(chain.capabilities["exact_likelihood"])
            with self.assertRaises(ValueError):
                chain.log_likelihood([0], [0.0])

    def test_stage_order_changes_the_result(self) -> None:
        """Clipping before and after noise differ (no universal order)."""
        clip = ClipStage(-1.0, 1.0)
        noise = NoiseStage(WhiteNoise(1.0))
        a = MeasurementChain([clip, noise]).simulate(
            [5.0] * 2000, 1.0, random.Random(1)
        )
        b = MeasurementChain([noise, clip]).simulate(
            [5.0] * 2000, 1.0, random.Random(1)
        )
        self.assertLessEqual(max(b.output), 1.0)
        self.assertGreater(max(a.output), 1.0)
        # the latent prediction applies the clip in both orders
        self.assertEqual(a.latent, b.latent)

    def test_colored_noise_stage_has_the_model_variance(self) -> None:
        """A Gauss-Markov stage adds noise with the stationary variance."""
        chain = MeasurementChain([NoiseStage(GaussMarkov(1.0, 5.0))])
        n = 4000
        rng = random.Random(23)
        firsts = [chain.simulate([0.0], 1.0, rng).output[0] for _ in range(n)]
        self.within_mcse(statistics.pvariance(firsts), 1.0, math.sqrt(2.0 / n))
        self.assertTrue(chain.capabilities["stochastic"])

    def test_dithered_chain_averages_without_bias(self) -> None:
        """Subtractive dither removes the bias that an undithered chain keeps."""
        quant = Quantizer(1.0)
        q = [2.3] * 20000
        plain = MeasurementChain([QuantizeStage(quant)]).simulate(
            q, 1.0, random.Random(1)
        )
        self.close(statistics.fmean(plain.output), 2.0)
        dith = MeasurementChain(
            [QuantizeStage(quant, Dither("rectangular", subtractive=True))]
        ).simulate(q, 1.0, random.Random(1))
        se = statistics.stdev(dith.output) / math.sqrt(len(q))
        self.within_mcse(statistics.fmean(dith.output), 2.3, se)
        # the raw integer codes and the dither values are preserved
        self.assertIsNotNone(dith.readings)
        assert dith.readings is not None
        self.assertEqual(len(dith.readings), len(q))
        self.assertTrue(all(isinstance(r.reading.code, int) for r in dith.readings))

    def test_linearize_affine_and_polynomial(self) -> None:
        """Derivatives by the chain rule against analytic and finite differences."""
        chain = MeasurementChain(
            [
                ResponseStage(PolynomialResponse((0.5, 2.0, 0.3), (-5.0, 5.0))),
                DriftStage(LinearDrift(0.1)),
                NoiseStage(WhiteNoise(1.0)),
                QuantizeStage(Quantizer(1.0)),
            ]
        )
        q = [-1.0, 0.0, 2.0]
        lin = chain.linearize(q)
        self.assertEqual(lin.warnings, ())
        for qk, d in zip(q, lin.derivative, strict=True):
            self.close(d, 2.0 + 0.6 * qk)
            h = 1e-5
            up = chain.predict_latent([qk + h])[0]
            dn = chain.predict_latent([qk - h])[0]
            self.close((up - dn) / (2.0 * h), d, rel=1e-8)
        affine = MeasurementChain([ResponseStage(AffineResponse(-3.0, 1.0))])
        self.assertEqual(affine.linearize([0.0, 1.0]).derivative, (-3.0, -3.0))

    def test_linearize_warns_at_nonsmooth_points(self) -> None:
        """Extrapolation and clip bounds produce warnings, not numbers."""
        chain = MeasurementChain(
            [
                ResponseStage(AffineResponse(1.0, 0.0, valid_range=(0.0, 10.0))),
                ClipStage(2.0, 8.0),
            ]
        )
        lin = chain.linearize([5.0, 2.0, 9.0, 12.0])
        self.assertEqual(lin.derivative[0], 1.0)
        self.assertTrue(math.isnan(lin.derivative[1]))
        self.assertEqual(lin.derivative[2], 0.0)
        self.assertEqual(lin.derivative[3], 0.0)
        self.assertEqual(len(lin.warnings), 2)
        self.assertIn("outside the calibrated range", lin.warnings[0])
        self.assertIn("not differentiable", lin.warnings[1])

    def test_capability_flags(self) -> None:
        """Invertible, differentiable and stochastic flags."""
        resp = ResponseStage(AffineResponse(1.0))
        self.assertEqual(
            MeasurementChain([resp]).capabilities,
            {
                "exact_likelihood": False,
                "invertible": True,
                "differentiable": True,
                "stochastic": False,
            },
        )
        caps = self.white_chain().capabilities
        self.assertTrue(caps["exact_likelihood"] and caps["stochastic"])
        self.assertFalse(caps["invertible"] or caps["differentiable"])

    def test_chain_carries_its_spec(self) -> None:
        """The record travels with the chain."""
        spec = InstrumentSpec("ADC-1", (-3.0, 3.0), resolution=1.0)
        chain = MeasurementChain([QuantizeStage(Quantizer(1.0))], spec=spec)
        self.assertIs(chain.spec, spec)


if __name__ == "__main__":
    unittest.main()
