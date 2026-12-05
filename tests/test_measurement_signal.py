"""Tests for spectra, Allan-family stability and the uncertainty of a mean.

Every expected number comes from a fixture of the measurement roadmap
(``docs/research/measurement-roadmap/20_ORACLE_FIXTURES.md``) with its ID in
the test name; analytic values are compared at relative 1e-12 with the
formula recomputed here, stored values within half a unit of their last
digit. Monte Carlo runs are independent checks within their standard error,
never expected values.

References:
    [REF-COOLEY-TUKEY-1965], [REF-HARRIS-1978], [REF-WELCH-1967],
    [REF-ALLAN-1966], [REF-RILEY-2008], [REF-POSSOLO-2015].

"""

from __future__ import annotations

import math
import random
import statistics
import unittest

from uncertis.measurement import (
    FirstOrderSensor,
    arma_mean_fit,
    continuous_first_order_step,
    dft,
    first_order_step_response,
    hann_window,
    idft,
    long_run_mean_uncertainty,
    parseval_residual,
    rfft,
    stability_estimate,
    stability_suite,
    welch_psd,
    window_constants,
    zoh_first_order,
)
from uncertis.numerics.linalg import solve_spd

# FX-10-TN1900-E20: readings in degC minus 50, one per minute.
E20_READINGS = [
    0.1024, 0.1054, 0.1026, 0.1042, 0.1026, 0.1039, 0.1065, 0.1052, 0.1067,
    0.1072, 0.1054, 0.1049, 0.1082, 0.1039, 0.1052, 0.1085, 0.1088, 0.1075,
    0.1085, 0.1098, 0.107, 0.106, 0.1067, 0.1065, 0.1072, 0.1062, 0.1085,
    0.1062, 0.1034, 0.1049, 0.1044, 0.1057, 0.106, 0.1082, 0.1052, 0.106,
    0.1057, 0.1072, 0.1072, 0.1077, 0.1103, 0.109, 0.1077, 0.1082, 0.1067,
    0.1098, 0.1057, 0.106, 0.1019, 0.1021, 0.0993, 0.1014, 0.0965, 0.1014,
    0.0996, 0.0993, 0.1003, 0.1006, 0.1026, 0.1014, 0.1039, 0.1044, 0.1024,
    0.1037, 0.106, 0.1024, 0.1039, 0.107, 0.1054, 0.1065, 0.1072, 0.1065,
    0.1085, 0.108, 0.1093, 0.109, 0.1128, 0.108, 0.1108, 0.1085, 0.108,
    0.11, 0.1065, 0.1062, 0.1057, 0.1052, 0.1057, 0.1034, 0.1037, 0.1009,
    0.1009, 0.1044, 0.1021, 0.1021, 0.1029, 0.1037, 0.1049, 0.1082, 0.1044,
    0.1067,
]  # fmt: skip

# FX-10-SP1065-SUITES: NIST SP 1065 Tables 30 and 31 as printed.
NBS_DATA = [892.0, 809.0, 823.0, 798.0, 671.0, 644.0, 883.0, 903.0, 677.0]
SUITE_PRINTED = {
    "NBS_m1": {
        "ADEV": "91.22945",
        "OADEV": "91.22945",
        "MDEV": "91.22945",
        "TDEV": "52.671347",
        "HDEV": "70.806073",
        "OHDEV": "70.806073",
        "TOTDEV": "91.22945",
    },
    "NBS_m2": {
        "ADEV": "115.80821",
        "OADEV": "85.95287",
        "MDEV": "74.788493",
        "TDEV": "86.358314",
        "HDEV": "116.79799",
        "OHDEV": "85.614872",
        "TOTDEV": "93.903791",
    },
    "1000_m1": {
        "ADEV": "0.29223188",
        "OADEV": "0.29223188",
        "MDEV": "0.29223188",
        "TDEV": "0.16872015",
        "HDEV": "0.29438833",
        "OHDEV": "0.29438833",
        "TOTDEV": "0.29223188",
    },
    "1000_m10": {
        "ADEV": "0.099657361",
        "OADEV": "0.091599534",
        "MDEV": "0.061723764",
        "TDEV": "0.35636232",
        "HDEV": "0.10527542",
        "OHDEV": "0.095810832",
        "TOTDEV": "0.091347433",
    },
    "1000_m100": {
        "ADEV": "0.038978043",
        "OADEV": "0.03241343",
        "MDEV": "0.021709209",
        "TDEV": "1.2533818",
        "HDEV": "0.039108606",
        "OHDEV": "0.032376383",
        "TOTDEV": "0.034065303",
    },
}


def half_unit(text: str) -> float:
    """Return half a unit in the last digit of a decimal written as text.

    Args:
        text: Decimal number as stored or printed.

    Returns:
        ``0.5 * 10**(-decimals)``.

    References:
        [REF-RILEY-2008]. No mathematical equation is evaluated.

    """
    decimals = len(text.split(".")[1]) if "." in text else 0
    return 0.5 * 10.0 ** (-decimals)


class StoredValueMixin(unittest.TestCase):
    """Assertion against a stored or printed decimal."""

    def assertStored(self, actual: float, text: str) -> None:
        """Assert ``actual`` equals the decimal ``text`` to its last digit.

        Args:
            actual: Computed value.
            text: Stored or printed value.

        References:
            [REF-RILEY-2008]. No mathematical equation is evaluated.

        """
        self.assertLessEqual(
            abs(actual - float(text)), half_unit(text), msg=f"{actual} vs {text}"
        )


def suite_generator() -> list[float]:
    """Return the 1000-point SP 1065 set, starting with the seed itself.

    Returns:
        ``y_i = n_i / 2147483647`` for ``n_(i+1) = 16807 n_i mod 2147483647``,
        ``n_0 = 1234567890``, ``i = 0 .. 999``.

    References:
        [REF-RILEY-2008]. No mathematical equation is evaluated.

    """
    n = 1234567890
    out = []
    for _ in range(1000):
        out.append(n / 2147483647)
        n = 16807 * n % 2147483647
    return out


class DftTests(unittest.TestCase):
    """DFT convention, Parseval and window constants (FX-10-DFT)."""

    def signal(self) -> list[float]:
        """Return ``1 + 3 cos(2 pi 5 n / 64)``.

        Returns:
            The 64 samples.

        References:
            [EQ-MEAS-SIG-001]. No mathematical equation is evaluated.

        """
        return [1.0 + 3.0 * math.cos(2 * math.pi * 5 * n / 64) for n in range(64)]

    def test_fx_10_dft_bins(self) -> None:
        """FX-10-DFT: X_0 = 64, X_5 = 96 (and its mirror), all others zero."""
        spec = dft(self.signal())
        self.assertAlmostEqual(spec[0].real, 64.0, delta=1e-12)
        self.assertAlmostEqual(spec[5].real, 96.0, delta=1e-12)
        self.assertAlmostEqual(spec[59].real, 96.0, delta=1e-12)
        for k, c in enumerate(spec):
            if k not in (0, 5, 59):
                self.assertLess(abs(c), 1e-12, msg=f"bin {k}")

    def test_fx_10_dft_parseval(self) -> None:
        """FX-10-DFT: the Parseval residual is zero to rounding."""
        x = self.signal()
        self.assertLess(abs(parseval_residual(x)), 1e-12 * sum(v * v for v in x))

    def test_fx_10_dft_direct_equals_fft(self) -> None:
        """FX-10-DFT: the direct sum and the radix-2 FFT agree."""
        x = self.signal()
        a, b = dft(x, method="direct"), dft(x, method="fft")
        self.assertLess(max(abs(p - q) for p, q in zip(a, b, strict=True)), 1e-12)

    def test_fx_10_dft_inverse_any_length(self) -> None:
        """FX-10-DFT: the inverse (scaled by 1/N) returns the samples."""
        for n in (64, 12, 7):
            rng = random.Random(n)
            x = [rng.gauss(0, 1) for _ in range(n)]
            back = idft(dft(x))
            err = max(abs(p - q) for p, q in zip(x, back, strict=True))
            self.assertLess(err, 1e-12)

    def test_fx_10_dft_non_power_of_two(self) -> None:
        """FX-10-DFT: a length-12 transform equals the defining sum."""
        x = [float(v) for v in range(12)]
        spec = dft(x)
        for k in range(12):
            ref = sum(
                x[j]
                * complex(
                    math.cos(2 * math.pi * k * j / 12),
                    -math.sin(2 * math.pi * k * j / 12),
                )
                for j in range(12)
            )
            self.assertLess(abs(spec[k] - ref), 1e-12)

    def test_fx_10_dft_dc_and_nyquist_real(self) -> None:
        """FX-10-DFT: the half spectrum has N/2 + 1 bins, DC and Nyquist real."""
        half = rfft(self.signal())
        self.assertEqual(len(half), 33)
        self.assertLess(abs(half[0].imag), 1e-12)
        self.assertLess(abs(half[32].imag), 1e-12)

    def test_fx_10_dft_refusals(self) -> None:
        """FX-10-DFT: the radix-2 path refuses other lengths; empty is refused."""
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            dft([1.0, 2.0, 3.0], method="fft")
        with self.assertRaises(ValueError):
            dft([])

    def test_fx_10_dft_hann_constants(self) -> None:
        """FX-10-DFT: periodic Hann has coherent gain 0.5 and ENBW 1.5 bins."""
        wc = window_constants(hann_window(64))
        self.assertAlmostEqual(wc.coherent_gain, 0.5, delta=5e-13)
        self.assertAlmostEqual(wc.enbw_bins, 1.5, delta=1.5e-12)
        self.assertAlmostEqual(wc.power_gain, 0.375, delta=4e-13)
        sym = window_constants(hann_window(64, periodic=False))
        self.assertGreater(abs(sym.enbw_bins - 1.5), 1e-4)

    def test_fx_10_dft_window_amplitude(self) -> None:
        """FX-10-DFT: an on-bin sinusoid keeps coherent-gain times amplitude."""
        w = hann_window(64)
        x = [3.0 * math.cos(2 * math.pi * 5 * n / 64) * w[n] for n in range(64)]
        self.assertAlmostEqual(abs(dft(x)[5]) * 2 / 64, 3.0 * 0.5, delta=1e-12)


class PsdTests(unittest.TestCase):
    """One-sided PSD level and Parseval in physical units (FX-10-PSD-WHITE)."""

    def test_fx_10_psd_white_level_and_variance(self) -> None:
        """FX-10-PSD-WHITE: level 2 sigma^2 / fs and integral sigma^2."""
        rng = random.Random(100001)
        sigma, fs, length, count = 0.3, 100.0, 4096, 200
        x = [rng.gauss(0.0, sigma) for _ in range(length * count)]
        spec = welch_psd(x, fs, segment_length=length)
        self.assertEqual(spec.n_segments, count)
        interior = spec.density[1 : length // 2]
        level = sum(interior) / len(interior)
        expected = 2 * sigma**2 / fs
        self.assertAlmostEqual(expected, 0.0018, delta=1e-15)
        mcse = expected / math.sqrt(count * len(interior))
        self.assertLess(abs(level - expected), 5 * mcse)
        self.assertLess(abs(spec.power - sigma**2), 0.01 * sigma**2)
        # Exact Parseval: a rectangular window integrates to the mean square.
        mean_square = sum(v * v for v in x) / len(x)
        self.assertAlmostEqual(spec.power / mean_square, 1.0, delta=1e-12)

    def test_fx_10_psd_white_hann_level(self) -> None:
        """FX-10-PSD-WHITE: the Hann-weighted level matches the rectangular one."""
        rng = random.Random(100002)
        x = [rng.gauss(0.0, 0.3) for _ in range(256 * 40)]
        spec = welch_psd(x, 100.0, segment_length=256, window=hann_window(256))
        interior = spec.density[1:127]
        level = sum(interior) / len(interior)
        mcse = 0.0018 / math.sqrt(40 * len(interior))
        self.assertLess(abs(level - 0.0018), 6 * mcse)
        self.assertAlmostEqual(spec.enbw_hz, 1.5 * 100.0 / 256, delta=1e-12)

    def test_fx_10_psd_white_sine_power(self) -> None:
        """FX-10-PSD-WHITE: a sinusoid of amplitude A integrates to A^2 / 2."""
        n, fs = 128, 8.0
        x = [2.0 * math.sin(2 * math.pi * 4 * k / n) for k in range(n)]
        self.assertAlmostEqual(welch_psd(x, fs).power, 2.0, delta=1e-12)

    def test_fx_10_psd_white_overlap_and_detrend(self) -> None:
        """FX-10-PSD-WHITE: overlap sets the segment count; the mean is removable."""
        x = [5.0 + math.sin(0.3 * k) for k in range(100)]
        a = welch_psd(x, 1.0, segment_length=32, overlap=16, detrend="mean")
        self.assertEqual(a.n_segments, 5)
        self.assertTrue(math.isnan(a.dof))
        self.assertLess(a.density[0], 1e-12)
        self.assertEqual(welch_psd(x, 1.0, segment_length=50).dof, 4.0)
        with self.assertRaises(ValueError):
            welch_psd(x, 1.0, segment_length=32, overlap=32)
        with self.assertRaises(ValueError):
            welch_psd(x, 0.0)


class FirstOrderTests(StoredValueMixin):
    """Exact ZOH discretisation (FX-10-ZOH-FIRST-ORDER)."""

    def test_fx_10_zoh_first_order_pole(self) -> None:
        """FX-10-ZOH-FIRST-ORDER: a = exp(-dt / tau) = 0.8187307531."""
        z = zoh_first_order(0.5, 0.1)
        self.assertStored(z.a, "0.8187307531")
        self.assertAlmostEqual(z.a, math.exp(-0.2), delta=1e-12)
        self.assertAlmostEqual(z.a + z.b, 1.0, delta=1e-15)

    def test_fx_10_zoh_first_order_step(self) -> None:
        """FX-10-ZOH-FIRST-ORDER: z_10 equals the continuous response at 1 s."""
        z = first_order_step_response(0.5, 0.1, 11)
        self.assertEqual(z[0], 0.0)
        self.assertStored(z[10], "0.8646647168")
        self.assertStored(continuous_first_order_step(1.0, 0.5), "0.8646647168")
        for k, v in enumerate(z):
            ref = 1.0 - math.exp(-0.1 * k / 0.5)
            self.assertAlmostEqual(v, ref, delta=1e-12)

    def test_fx_10_zoh_first_order_matches_sensor(self) -> None:
        """FX-10-ZOH-FIRST-ORDER: the helper is the instrument model's run."""
        sensor = FirstOrderSensor(0.5, 0.1)
        self.assertEqual(
            sensor.run([1.0] * 11), first_order_step_response(0.5, 0.1, 11)
        )

    def test_fx_10_zoh_first_order_small_step_gain(self) -> None:
        """FX-10-ZOH-FIRST-ORDER: expm1 keeps the gain exact for dt << tau."""
        r = 1e-9
        b = zoh_first_order(1.0, r).b
        self.assertAlmostEqual(b / r, 1.0 - r / 2, delta=1e-15)
        with self.assertRaises(ValueError):
            zoh_first_order(0.0, 0.1)


class StabilityTests(StoredValueMixin):
    """SP 1065 validation suites and the white-noise slope."""

    def check_suite(self, y: list[float], key: str, m: int) -> None:
        """Compare the seven deviations at one averaging factor with print.

        Args:
            y: Frequency data.
            key: Fixture key such as ``NBS_m1``.
            m: Averaging factor.

        References:
            [EQ-MEAS-SIG-005]. No mathematical equation is evaluated.

        """
        got = stability_suite(y, 1.0, m)
        for name, text in SUITE_PRINTED[key].items():
            self.assertStored(got[name], text)

    def test_fx_10_sp1065_suites_nbs(self) -> None:
        """FX-10-SP1065-SUITES: the nine-point NBS set at m = 1 and 2."""
        self.check_suite(NBS_DATA, "NBS_m1", 1)
        self.check_suite(NBS_DATA, "NBS_m2", 2)

    def test_fx_10_sp1065_suites_generator(self) -> None:
        """FX-10-SP1065-SUITES: generator values and the 1000-point set."""
        n, seen = 1234567890, []
        for _ in range(4):
            seen.append(n)
            n = 16807 * n % 2147483647
        self.assertEqual(seen[1:], [395529916, 1209410747, 633705974])
        y = suite_generator()
        self.assertEqual(len(y), 1000)
        self.assertStored(statistics.fmean(y), "0.4897745")
        self.assertStored(statistics.stdev(y), "0.2884664")

    def test_fx_10_sp1065_suites_1000(self) -> None:
        """FX-10-SP1065-SUITES: the 1000-point set at m = 1, 10 and 100."""
        y = suite_generator()
        for m in (1, 10, 100):
            self.check_suite(y, f"1000_m{m}", m)

    def test_fx_10_sp1065_suites_overlap_is_distinct(self) -> None:
        """FX-10-SP1065-SUITES: overlapping differs from non-overlapping at 10."""
        y = suite_generator()
        a = stability_estimate(y, 1.0, 10, "avar")
        o = stability_estimate(y, 1.0, 10, "oavar")
        self.assertAlmostEqual(
            stability_estimate(y, 1.0, 1, "avar").variance,
            stability_estimate(y, 1.0, 1, "oavar").variance,
            delta=1e-15,
        )
        self.assertGreater(abs(a.deviation - o.deviation), 1e-3)
        self.assertEqual(o.n_terms, 1000 - 20 + 1)
        self.assertEqual(a.n_terms, 100 - 1)

    def test_fx_10_allan_white_slope(self) -> None:
        """FX-10-ALLAN-WHITE: AVAR(m) = sigma^2 / m within 10 % (one seed)."""
        rng = random.Random(100003)
        y = [rng.gauss(0.0, 1.0) for _ in range(65536)]
        for m, expected in ((1, 1.0), (4, 0.25), (16, 0.0625), (64, 0.015625)):
            est = stability_estimate(y, 1.0, m, "oavar")
            self.assertLess(abs(est.variance / expected - 1.0), 0.10, msg=f"m={m}")
            self.assertEqual(est.tau, float(m))

    def test_fx_10_allan_white_exact_drift(self) -> None:
        """FX-10-ALLAN-WHITE: a linear drift d per sample gives d^2 m^2 / 2."""
        d = 3.0
        y = [d * i for i in range(200)]
        for m in (1, 4, 16):
            for name in ("avar", "oavar"):
                v = stability_estimate(y, 1.0, m, name).variance
                self.assertAlmostEqual(v, d * d * m * m / 2, delta=1e-10 * v)

    def test_fx_10_sp1065_suites_tau0_scaling(self) -> None:
        """FX-10-SP1065-SUITES: TDEV = tau MDEV / sqrt(3); tau0 scales tau, not ADEV."""
        y = suite_generator()
        s1 = stability_suite(y, 1.0, 10)
        s2 = stability_suite(y, 2.0, 10)
        self.assertAlmostEqual(s1["TDEV"], 10 * s1["MDEV"] / math.sqrt(3), delta=1e-12)
        self.assertAlmostEqual(s2["TDEV"], 2 * s1["TDEV"], delta=1e-12)
        self.assertAlmostEqual(s2["ADEV"], s1["ADEV"], delta=1e-12)

    def test_fx_10_sp1065_suites_refusals(self) -> None:
        """FX-10-SP1065-SUITES: bad estimators and factors are refused."""
        with self.assertRaises(ValueError):
            stability_estimate([1.0, 2.0, 3.0], 1.0, 1, "nope")
        with self.assertRaisesRegex(ValueError, "too few"):
            stability_estimate([1.0, 2.0, 3.0, 4.0], 1.0, 3, "oavar")
        with self.assertRaises(ValueError):
            stability_estimate([1.0, math.nan, 3.0, 4.0], 1.0, 1, "avar")


class ArmaMeanTests(StoredValueMixin):
    """Mean of an autocorrelated record (FX-10-TN1900-E20)."""

    def test_fx_10_tn1900_e20_estimates(self) -> None:
        """FX-10-TN1900-E20: mu, phi, theta, sigma, u(mu), naive u and ratio."""
        fit = arma_mean_fit(E20_READINGS)
        self.assertTrue(fit.converged)
        self.assertStored(50.0 + fit.mean, "50.10535")
        self.assertStored(fit.ar[0], "0.8574")
        self.assertStored(fit.ma[0], "-0.5114")
        self.assertStored(fit.ma[1], "0.3369")
        self.assertStored(fit.sigma, "0.00175")
        self.assertStored(fit.u_mean, "0.000953")
        self.assertStored(fit.u_naive, "0.00029")
        self.assertStored(fit.ratio, "3.29")
        self.assertStored(fit.long_run_u, "0.00101")

    def test_fx_10_tn1900_e20_dense_gls_variance(self) -> None:
        """FX-10-TN1900-E20: u(mu)^2 = sigma^2 / (1' R^-1 1) by a dense solve."""
        fit = arma_mean_fit(E20_READINGS)
        phi, (t1, t2) = fit.ar[0], fit.ma
        psi = [1.0, phi + t1]
        psi.append(phi * psi[1] + t2)
        while len(psi) < 600:
            psi.append(phi * psi[-1])
        n = len(E20_READINGS)
        gam = [sum(psi[j] * psi[j + h] for j in range(600 - h)) for h in range(n)]
        r = [[gam[abs(i - j)] for j in range(n)] for i in range(n)]
        sol = solve_spd(r, [1.0] * n)
        self.assertAlmostEqual(
            fit.u_mean**2, fit.sigma**2 / sum(sol), delta=1e-9 * fit.u_mean**2
        )

    def test_fx_10_tn1900_e20_naive_understates(self) -> None:
        """FX-10-TN1900-E20: the independent-sample u is about 3.3 times too small."""
        fit = arma_mean_fit(E20_READINGS)
        self.assertGreater(fit.ratio, 3.2)
        self.assertLess(fit.ratio, 3.4)
        self.assertTrue(math.isfinite(fit.aicc))

    def test_fx_10_tn1900_e20_long_run_formula(self) -> None:
        """FX-10-TN1900-E20: sigma |1 + sum theta| / ((1 - phi) sqrt(n))."""
        u = long_run_mean_uncertainty((0.8574,), (-0.5114, 0.3369), 0.00175, 100)
        expected = 0.00175 * abs(1 - 0.5114 + 0.3369) / ((1 - 0.8574) * 10.0)
        self.assertAlmostEqual(u, expected, delta=1e-12 * expected)
        with self.assertRaises(ValueError):
            long_run_mean_uncertainty((1.0,), (), 1.0, 10)

    def test_fx_10_tn1900_e20_order_zero_is_independent(self) -> None:
        """FX-10-TN1900-E20: ARMA(0,0) is independent readings, u = sigma/sqrt(n)."""
        rng = random.Random(100004)
        x = [rng.gauss(2.0, 0.5) for _ in range(50)]
        fit = arma_mean_fit(x, ar_order=0, ma_order=0)
        self.assertAlmostEqual(fit.mean, statistics.fmean(x), delta=1e-12)
        self.assertAlmostEqual(fit.u_mean, fit.sigma / math.sqrt(50), delta=1e-12)

    def test_fx_10_tn1900_e20_refusals(self) -> None:
        """FX-10-TN1900-E20: constant, short or non-stationary input is refused."""
        with self.assertRaisesRegex(ValueError, "constant"):
            arma_mean_fit([1.0] * 20)
        with self.assertRaisesRegex(ValueError, "long enough"):
            arma_mean_fit([1.0, 2.0, 3.0])
        with self.assertRaisesRegex(ValueError, "stationary"):
            arma_mean_fit(E20_READINGS, start=(1.1, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
